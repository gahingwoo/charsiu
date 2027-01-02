// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The device shim: /dev/accel/accel0 through the mainline rocket uAPI.
 *
 * rocket is a generic register command submitter. It owns no op set: a job is a
 * buffer of register writes plus the BOs they address, and what the NPU computes
 * is entirely a userspace matter. That is why an open LLM runtime is possible at
 * all without touching the kernel.
 *
 * Four ioctls, and the ordering rule that goes with them:
 *
 *   CREATE_BO   allocate, and get back a handle, a DMA address for the register
 *               stream to point at, and an mmap offset for the CPU
 *   PREP_BO     take CPU ownership before reading or writing through the map
 *   FINI_BO     give it back before submitting
 *   SUBMIT      run the tasks
 *
 * PREP and FINI are the cache maintenance. Skipping them does not fail, it
 * returns stale data, which is the worst kind of bug to chase on an accelerator.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"
#include "rocket_uapi.h"

/*
 * WHAT THIS LAYER ITSELF COSTS, COUNTED WHERE THE WINDOWS LAYER COUNTS IT.
 *
 * The Windows device layer (woa-rockchip-npu, port/device_rknpu.c) has printed
 * a line of counters per device since its first board run: how many SUBMITs
 * and WAITs, what each took on the wall, how many buffers were cleaned. This
 * one printed nothing but the spin, so "Windows spends N us a call in the
 * driver" had no Linux number to stand next to that was taken the same way:
 * the Linux numbers came from the backends' own profilers, which time a call
 * shape, not an ioctl.
 *
 * CHARSIU_DEV_STATS=1 prints one "charsiu devstat" line per device at close,
 * as key=value so a script reads the same line on both systems:
 *
 *   submits jobs tasks submit_us    SUBMIT ioctls, what they carried, their
 *                                   wall time (the ioctl only)
 *   waits wait_us                   charsiu_bo_prep calls and their wall time,
 *                                   the spin included
 *   prep_calls prep_bytes           PREP_BO ioctls (a wait that spins makes
 *                                   several) and the buffer bytes they named:
 *                                   rocket syncs the whole buffer on every
 *                                   one, a poll that says busy included, so
 *                                   this is what the kernel was asked to walk
 *   polls poll_busy poll_us         charsiu_bo_poll calls, those that said
 *                                   busy, their wall time
 *   finis fini_us fini_bytes        FINI_BO ioctls, likewise
 *   allocs alloc_bytes alloc_us     buffers made (CREATE_BO and mmap)
 *
 * Times are totals in microseconds; a call that fails is still a call. Off,
 * nothing is timed and nothing is counted: each entry point tests one int.
 * The arithmetic and the bytes are not touched either way.
 */
struct dev_stats {
	uint64_t submits, jobs, tasks, submit_ns;
	uint64_t waits, wait_ns, prep_calls, prep_bytes;
	uint64_t polls, poll_busy, poll_ns;
	uint64_t finis, fini_ns, fini_bytes;
	uint64_t allocs, alloc_bytes, alloc_ns;
};

struct charsiu_device {
	int fd;
	struct charsiu_bo reserve;   /* holds IOVA 0 so nothing real lands there */
	int stats;                   /* CHARSIU_DEV_STATS, read at open */
	unsigned index;              /* open order, to tell the lines apart */
	struct dev_stats st;
};

/* one device is used from the decode thread and from the pool at once */
#define ST_ADD(dev, field, v) \
	__atomic_add_fetch(&(dev)->st.field, (uint64_t)(v), __ATOMIC_RELAXED)

static uint64_t mono_ns(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* PREP_BO, counted: every one of them syncs all of bo->size in the kernel */
static int prep_ioctl(struct charsiu_device *dev, struct drm_rocket_prep_bo *req,
		      const struct charsiu_bo *bo)
{
	if (dev->stats) {
		ST_ADD(dev, prep_calls, 1);
		ST_ADD(dev, prep_bytes, bo->size);
	}
	return ioctl(dev->fd, DRM_IOCTL_ROCKET_PREP_BO, req);
}

static void stats_say(const struct charsiu_device *dev)
{
	const struct dev_stats *s = &dev->st;

	fprintf(stderr,
		"charsiu devstat os=linux driver=rocket dev=%u "
		"submits=%llu jobs=%llu tasks=%llu submit_us=%llu "
		"waits=%llu wait_us=%llu prep_calls=%llu prep_bytes=%llu "
		"polls=%llu poll_busy=%llu poll_us=%llu "
		"finis=%llu fini_us=%llu fini_bytes=%llu "
		"allocs=%llu alloc_bytes=%llu alloc_us=%llu\n",
		dev->index,
		(unsigned long long)s->submits, (unsigned long long)s->jobs,
		(unsigned long long)s->tasks, (unsigned long long)(s->submit_ns / 1000),
		(unsigned long long)s->waits, (unsigned long long)(s->wait_ns / 1000),
		(unsigned long long)s->prep_calls, (unsigned long long)s->prep_bytes,
		(unsigned long long)s->polls, (unsigned long long)s->poll_busy,
		(unsigned long long)(s->poll_ns / 1000),
		(unsigned long long)s->finis, (unsigned long long)(s->fini_ns / 1000),
		(unsigned long long)s->fini_bytes,
		(unsigned long long)s->allocs, (unsigned long long)s->alloc_bytes,
		(unsigned long long)(s->alloc_ns / 1000));
}

/*
 * A BOARD WITH NO DEBUGGER DESERVES BETTER THAN "Segmentation fault".
 *
 * Every crash this project has had on hardware arrived as that one word and
 * nothing else: no tensor, no shape, no stage. Two rounds went into narrowing
 * one of them to a four line function by rebuilding on the host under ASan,
 * which only worked because that particular bug also reproduced there. A bug
 * in the ioctl path does not.
 *
 * So leave a breadcrumb. charsiu_note() stores a pointer to a STATIC string
 * plus two numbers; the handler writes them and re-raises, so the shell still
 * reports the real signal and a core file is still produced.
 *
 * ASYNC SIGNAL SAFE, which rules out printf and every string function that
 * allocates. write() and a hand rolled integer are all that is allowed here,
 * and the note must point at a string literal or a buffer that outlives the
 * crash -- never at something on a stack that is about to be unwound.
 */
static const char *volatile note_what = "nothing yet";
static volatile unsigned long note_a, note_b;

void charsiu_note(const char *what, unsigned long a, unsigned long b)
{
	note_what = what;
	note_a = a;
	note_b = b;
}

static void note_num(char *buf, size_t *at, unsigned long v)
{
	char t[24];
	int n = 0;

	if (!v) { buf[(*at)++] = '0'; return; }
	while (v && n < 24) { t[n++] = (char)('0' + v % 10); v /= 10; }
	while (n) buf[(*at)++] = t[--n];
}

static void note_crash(int sig)
{
	char buf[256];
	size_t at = 0;
	const char *w = note_what;
	const char *p = "\ncharsiu: died in ";

	while (*p) buf[at++] = *p++;
	while (w && *w && at < sizeof(buf) - 48) buf[at++] = *w++;
	buf[at++] = ' '; buf[at++] = '(';
	note_num(buf, &at, note_a);
	buf[at++] = ','; buf[at++] = ' ';
	note_num(buf, &at, note_b);
	buf[at++] = ')'; buf[at++] = ' '; buf[at++] = 's'; buf[at++] = 'i';
	buf[at++] = 'g'; buf[at++] = '=';
	note_num(buf, &at, (unsigned long)sig);
	buf[at++] = '\n';
	if (write(2, buf, at) < 0) { /* nothing useful to do */ }

	signal(sig, SIG_DFL);
	raise(sig);
}

void charsiu_note_install(void)
{
	static int done;

	if (done || getenv("CHARSIU_NO_CRASH_NOTE"))
		return;
	done = 1;
	signal(SIGSEGV, note_crash);
	signal(SIGBUS, note_crash);
	signal(SIGILL, note_crash);
	signal(SIGFPE, note_crash);
}

/*
 * THE NODE IS NOT ALWAYS accel0. An accel device is numbered in the order
 * the class hands minors out, so unbinding rocket and binding it again gives
 * accel1, then accel2: after two unbind and rebind rounds on a ROCK 4D the
 * NPU was at accel2 and everything here opened accel0, found nothing, and
 * reported no hardware -- which reads exactly like a driver that failed to
 * probe. So with no path given, the accel nodes are tried in order and the
 * first that opens wins. CHARSIU_ACCEL names one outright.
 */
static int open_any_accel(void)
{
	const char *e = getenv("CHARSIU_ACCEL");
	char path[64];
	int fd, first = 0;
	static int said;

	if (e && *e)
		return open(e, O_RDWR | O_CLOEXEC);
	for (unsigned i = 0; i < 16; i++) {
		snprintf(path, sizeof(path), "/dev/accel/accel%u", i);
		fd = open(path, O_RDWR | O_CLOEXEC);
		if (fd >= 0)
			return fd;
		if (!i)
			first = errno;
	}
	/*
	 * SAY WHY, ONCE, IN THE WORDS OF THE FIX. The caller only says "no
	 * NPU", and the two causes a user hits have different fixes: a
	 * device that is there and is not theirs, and a device that is not
	 * there at all. accel0's errno is the one that tells them apart; the
	 * other fifteen are ENOENT on every board.
	 */
	if (!said++) {
		if (first == EACCES || first == EPERM)
			fprintf(stderr, "charsiu: this user cannot open "
				"/dev/accel/accel0 (%s); add it to that file's "
				"group (usually render: sudo usermod -aG render "
				"$USER) and log in again\n", strerror(first));
		else if (first == ENOENT)
			/* not "the driver is not loaded": a board booted
			 * on Rockchip's rknpu has a driver and no node */
			fprintf(stderr, "charsiu: no /dev/accel node (rocket "
				"driver not bound), so the NPU is not used; "
				"charsiu doctor says what is missing\n");
		else if (first)
			fprintf(stderr, "charsiu: /dev/accel/accel0: %s\n",
				strerror(first));
	}
	return -1;
}

/* a DT string list: is `want` one of its entries, exactly? */
static int dt_has(const char *list, size_t len, const char *want)
{
	for (size_t i = 0; i < len; i += strlen(list + i) + 1)
		if (!strcmp(list + i, want))
			return 1;
	return 0;
}

/* NUL separated, so the buffer is read whole and terminated; 0 if empty */
static size_t dt_read(const char *path, char *buf, size_t max)
{
	FILE *f = fopen(path, "rb");
	size_t n;

	if (!f)
		return 0;
	n = fread(buf, 1, max - 1, f);
	fclose(f);
	buf[n] = '\0';
	return n;
}

enum charsiu_soc charsiu_soc_detect(const char *root, char *what, size_t n)
{
	char path[512], dir[400], buf[512];
	struct dirent *d;
	size_t len;
	DIR *dp;

	if (!root)
		root = "";
	snprintf(dir, sizeof(dir), "%s/sys/bus/platform/drivers/rocket", root);
	dp = opendir(dir);
	while (dp && (d = readdir(dp))) {
		if (d->d_name[0] == '.')
			continue;
		snprintf(path, sizeof(path), "%s/%.64s/of_node/compatible", dir, d->d_name);
		len = dt_read(path, buf, sizeof(buf));
		if (!len)
			continue;   /* bind, unbind, module, uevent: not a core */
		closedir(dp);
		if (what)
			snprintf(what, n, "%s, from %s", buf, path);
		if (dt_has(buf, len, "rockchip,rk3576-rknn-core"))
			return CHARSIU_SOC_RK3576;
		if (dt_has(buf, len, "rockchip,rk3588-rknn-core"))
			return CHARSIU_SOC_RK3588;
		if (dt_has(buf, len, "rockchip,rk3568-rknn-core"))
			return CHARSIU_SOC_RK356X;
		return CHARSIU_SOC_OTHER;
	}
	if (dp)
		closedir(dp);
	/* rocket not bound or not loaded: the board says which SoC it is */
	snprintf(path, sizeof(path), "%s/proc/device-tree/compatible", root);
	len = dt_read(path, buf, sizeof(buf));
	if (!len) {
		if (what)
			snprintf(what, n, "no rocket core and no %s", path);
		return CHARSIU_SOC_UNKNOWN;
	}
	if (what)
		snprintf(what, n, "from %s", path);
	if (dt_has(buf, len, "rockchip,rk3576"))
		return CHARSIU_SOC_RK3576;
	if (dt_has(buf, len, "rockchip,rk3588") || dt_has(buf, len, "rockchip,rk3588s"))
		return CHARSIU_SOC_RK3588;
	if (dt_has(buf, len, "rockchip,rk3566") || dt_has(buf, len, "rockchip,rk3568"))
		return CHARSIU_SOC_RK356X;
	return CHARSIU_SOC_OTHER;
}

enum charsiu_soc charsiu_soc(char *what, size_t n)
{
	const char *e = getenv("CHARSIU_SOC");

	if (e && *e) {
		if (what)
			snprintf(what, n, "CHARSIU_SOC=%s", e);
		return !strcmp(e, "rk3576") ? CHARSIU_SOC_RK3576
		     : !strcmp(e, "rk3588") ? CHARSIU_SOC_RK3588
		     : !strcmp(e, "rk356x") ? CHARSIU_SOC_RK356X : CHARSIU_SOC_OTHER;
	}
	return charsiu_soc_detect(getenv("CHARSIU_SOC_ROOT"), what, n);
}

const char *charsiu_soc_name(enum charsiu_soc soc)
{
	switch (soc) {
	case CHARSIU_SOC_RK3576: return "rk3576";
	case CHARSIU_SOC_RK3588: return "rk3588";
	case CHARSIU_SOC_RK356X: return "rk356x";
	case CHARSIU_SOC_OTHER:  return "not an rk3576, rk3588 or rk356x";
	default:                 return "unknown";
	}
}

/*
 * The guard both opens share. ONE LINE, once per process: a runtime opens the
 * device from several places (the pool, its second core, the attention
 * mirror), and each would otherwise repeat it.
 */
static struct charsiu_device *open_on(const char *path, enum charsiu_soc want);

struct charsiu_device *charsiu_open(const char *path)
{
	return open_on(path, CHARSIU_SOC_RK3576);
}

struct charsiu_device *charsiu_open_rk3588(const char *path)
{
	return open_on(path, CHARSIU_SOC_RK3588);
}

struct charsiu_device *charsiu_open_rk356x(const char *path)
{
	return open_on(path, CHARSIU_SOC_RK356X);
}

/*
 * ONE PROCESS ON THE NPU AT A TIME.
 *
 * Two charsiu processes driving the NPU together give wrong numbers, not an
 * error: a chat opened on a TaishanPi 3M while a test was running printed
 * gibberish and "the NPU is SLOW", and an earlier board session saw a
 * correctness check report three models inconsistent for the same reason.
 * rocket accepts both clients; the result is what breaks. So the first
 * device open of a process takes an exclusive flock on a lock file and holds
 * it until the process exits. A second process says who holds it and waits.
 *
 * The lock is per process, not per fd: one process opens the device two or
 * three times (one per core, the fp16 mirror), and an flock on each fd would
 * wait on itself. The file, not the device node, carries it for the same
 * reason. /run/lock is shared by every user on Debian and Armbian; the file
 * is made world-writable so a second user can wait on it too. If no lock file
 * can be opened charsiu says so once and runs unlocked, as before.
 *
 *   CHARSIU_NPU_LOCK=0      no lock (two processes on purpose)
 *   CHARSIU_NPU_LOCK_FILE   another lock file (tests)
 */
int charsiu_npu_lock_holder(const char *file)
{
	char buf[32] = { 0 };
	int fd = open(file, O_RDONLY | O_CLOEXEC);
	ssize_t n;

	if (fd < 0)
		return 0;
	n = read(fd, buf, sizeof(buf) - 1);
	close(fd);
	return n > 0 ? atoi(buf) : 0;
}

int charsiu_npu_lock(void)
{
	static int lockfd = -2;
	const char *e = getenv("CHARSIU_NPU_LOCK");
	const char *file = getenv("CHARSIU_NPU_LOCK_FILE");
	char pid[32];
	int n;

	if (lockfd != -2)
		return lockfd >= 0 ? 0 : -1;
	lockfd = -1;
	if (e && !strcmp(e, "0"))
		return 0;
	if (!file || !*file)
		file = "/run/lock/charsiu-npu.lock";
	lockfd = open(file, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
	if (lockfd < 0) {
		fprintf(stderr, "charsiu: cannot open %s (%s), so nothing stops a "
			"second charsiu sharing the NPU and garbling both\n",
			file, strerror(errno));
		return -1;
	}
	(void)fchmod(lockfd, 0666);	/* only its owner can; others need not */
	if (flock(lockfd, LOCK_EX | LOCK_NB)) {
		int h = charsiu_npu_lock_holder(file);

		if (h > 0)
			fprintf(stderr, "charsiu: the NPU is in use by another "
				"charsiu (pid %d); waiting for it to finish "
				"(Ctrl-C to give up)\n", h);
		else
			fprintf(stderr, "charsiu: the NPU is in use by another "
				"charsiu; waiting for it to finish (Ctrl-C to "
				"give up)\n");
		while (flock(lockfd, LOCK_EX) && errno == EINTR)
			;
		fprintf(stderr, "charsiu: the NPU is free; going on\n");
	}
	n = snprintf(pid, sizeof(pid), "%d\n", (int)getpid());
	if (ftruncate(lockfd, 0) == 0)
		if (pwrite(lockfd, pid, (size_t)n, 0) < 0) {
			/* the pid is a courtesy for the next waiter */
		}
	return 0;
}

static struct charsiu_device *open_on(const char *path, enum charsiu_soc want)
{
	charsiu_note_install();
	struct charsiu_device *dev;
	char what[600];
	enum charsiu_soc soc = charsiu_soc(what, sizeof(what));
	static int said;
	int fd;

	if (soc != want) {
		if (!said++)
			fprintf(stderr, "charsiu: this NPU is %s (%s), and "
				"this register stream is the %s's, so the NPU is "
				"not opened and charsiu runs on the CPU "
				"(CHARSIU_SOC=%s overrides)\n",
				charsiu_soc_name(soc), what,
				charsiu_soc_name(want), charsiu_soc_name(want));
		return NULL;
	}
	charsiu_npu_lock();
	fd = path ? open(path, O_RDWR | O_CLOEXEC) : open_any_accel();
	if (fd < 0)
		return NULL;

	dev = calloc(1, sizeof(*dev));
	if (!dev) {
		close(fd);
		return NULL;
	}
	dev->fd = fd;
	{
		static unsigned opened;
		const char *e = getenv("CHARSIU_DEV_STATS");

		dev->index = __atomic_fetch_add(&opened, 1, __ATOMIC_RELAXED);
		dev->stats = e && *e && strcmp(e, "0");
	}

	/*
	 * Burn the first allocation.
	 *
	 * rocket hands out IOVA from a per fd drm_mm started at the IOMMU
	 * aperture, so the FIRST buffer object of an fd sits at address 0. That
	 * is a legal address for data, but the program counter is pointed at
	 * the register stream by writing its address into BASE_ADDRESS, and a
	 * stream at 0 is the one thing that cannot be told from an unset
	 * pointer. Mesa never meets this because it has allocated a dozen
	 * buffers before it builds a stream.
	 *
	 * Round 146 had a stream identical to Mesa's, entry for entry, and still
	 * timed out with its register stream at IOVA 0. Holding the address
	 * costs one page and removes the question.
	 */
	charsiu_bo_alloc(dev, 4096, &dev->reserve);
	return dev;
}

void charsiu_close(struct charsiu_device *dev)
{
	if (!dev)
		return;
	charsiu_bo_free(dev, &dev->reserve);
	if (dev->stats)
		stats_say(dev);
	close(dev->fd);
	free(dev);
}

size_t charsiu_bo_bytes_live, charsiu_bo_bytes_peak;

void charsiu_bo_count(long long delta)
{
	size_t now = __atomic_add_fetch(&charsiu_bo_bytes_live, (size_t)delta,
					__ATOMIC_RELAXED);

	if (delta > 0 && now > __atomic_load_n(&charsiu_bo_bytes_peak, __ATOMIC_RELAXED))
		__atomic_store_n(&charsiu_bo_bytes_peak, now, __ATOMIC_RELAXED);
}

int charsiu_bo_alloc(struct charsiu_device *dev, size_t size, struct charsiu_bo *bo)
{
	struct drm_rocket_create_bo req = { 0 };
	uint64_t t0;
	void *map;

	if (!dev || !bo || !size)
		return -EINVAL;

	t0 = dev->stats ? mono_ns() : 0;
	req.size = (uint32_t)size;
	if (ioctl(dev->fd, DRM_IOCTL_ROCKET_CREATE_BO, &req))
		return -errno;

	map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
		   dev->fd, (off_t)req.offset);
	if (map == MAP_FAILED)
		return -errno;

	bo->handle = req.handle;
	bo->dma_address = req.dma_address;
	bo->size = size;
	bo->map = map;
	charsiu_bo_count((long long)size);
	if (dev->stats) {
		ST_ADD(dev, alloc_ns, mono_ns() - t0);
		ST_ADD(dev, allocs, 1);
		ST_ADD(dev, alloc_bytes, size);
	}
	return 0;
}

void charsiu_bo_free(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	struct drm_gem_close req = { 0 };

	if (!bo || !bo->map)
		return;
	munmap(bo->map, bo->size);
	bo->map = NULL;
	charsiu_bo_count(-(long long)bo->size);
	/*
	 * And give the HANDLE back, which this did not do. rocket has no
	 * DESTROY_BO of its own, so the generic GEM close is it, and without it
	 * anything that allocates per shape rather than once leaks every buffer
	 * until the process exits. The shape sweep in charsiu_bench is the first
	 * thing here that allocates in a loop, and it would have leaked about
	 * 300 MB of IOVA in seven iterations.
	 */
	if (dev && bo->handle) {
		req.handle = bo->handle;
		ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &req);
		bo->handle = 0;
	}
}

static int bo_prep(struct charsiu_device *dev, struct charsiu_bo *bo,
		   int64_t timeout_ns)
{
	struct drm_rocket_prep_bo req = { 0 };
	struct timespec now;

	/*
	 * THE KERNEL WANTS AN ABSOLUTE DEADLINE, not a duration.
	 * drm_timeout_abs_to_jiffies() reads this field as CLOCK_MONOTONIC
	 * nanoseconds, so passing a duration asks it to wait until a moment
	 * that has already gone, it computes a timeout of zero, and the wait
	 * returns -EBUSY immediately without waiting for anything.
	 *
	 * Round 148: every one of charsiu's submits reported "wait FAILED -16"
	 * and that was read as the job hanging. The job may well have been
	 * running; the tool then exited, closing the fd and tearing down the
	 * buffers under an NPU that was still reading them. This function takes
	 * a duration, which is what a caller means, and converts it.
	 */
	clock_gettime(CLOCK_MONOTONIC, &now);
	timeout_ns += (int64_t)now.tv_sec * 1000000000LL + now.tv_nsec;

	req.handle = bo->handle;
	/*
	 * SPIN BEFORE SLEEPING, BECAUSE THE SLEEP IS WHAT COSTS.
	 *
	 * The kernel's wait is dma_resv_wait_timeout(): the task sleeps, the
	 * NPU finishes, the hardirq wakes an irq thread, the thread signals
	 * the fence, the fence wakes this task. On this SoC a CPU that went
	 * idle for that wait may have entered CPU_SLEEP, whose exit latency
	 * the device tree puts at 250 us -- and a decode step waits about 150
	 * times. The driver's own cost model reads 130 us of floor per call.
	 *
	 * An absolute deadline that has already passed makes the same ioctl a
	 * POLL: drm_timeout_abs_to_jiffies() turns it into a zero wait that
	 * returns -EBUSY at once if the job is still running (round 148 found
	 * this by passing a duration where an absolute time was wanted). So
	 * for up to CHARSIU_NPU_SPIN_US the CPU asks instead of sleeping,
	 * never leaves C0, and sees the completion one ioctl after it lands.
	 * Past that it sleeps as before. The bytes and the arithmetic are
	 * untouched; this is only where the waiter stands.
	 *
	 * Off unless asked, until phase 21 has priced it against the arm that
	 * disables CPU_SLEEP outright.
	 */
	{
		static long spin_us = -1;

		if (spin_us < 0) {
			const char *e = getenv("CHARSIU_NPU_SPIN_US");

			/*
			 * 200 SINCE r411, WHICH IS THE FIRST TIME IT WAS
			 * PRICED. Phase 20 wrote it and left it off "until
			 * phase 21 has priced it against the arm that disables
			 * CPU_SLEEP outright", and phase 21 never did.
			 *
			 * 852 tokens, three repeats, arms rotated: 6355 ms at
			 * 0 against 6279 at 200 and 6292 at 1000, text byte
			 * identical in all three. The poll wins 81% of 6476
			 * waits at 200 us with a mean of 73, and the 19% that
			 * fall back polled 252 us first -- which is why 1000
			 * is not better: it spends four times as long on the
			 * waits it was never going to win.
			 */
			spin_us = e ? atol(e) : 200;
		}
		if (spin_us > 0) {
			charsiu_spin_tries++;
			int64_t t0 = (int64_t)now.tv_sec * 1000000000LL
				   + now.tv_nsec;

			req.timeout_ns = 1;    /* long past: a poll */
			for (;;) {
				struct timespec t;
				int64_t el;

				if (!prep_ioctl(dev, &req, bo)) {
					clock_gettime(CLOCK_MONOTONIC, &t);
					charsiu_spin_won++;
					charsiu_spin_won_us +=
						((int64_t)t.tv_sec * 1000000000LL
						 + t.tv_nsec - t0) / 1000;
					return 0;
				}
				if (errno != EBUSY && errno != EINTR)
					return -errno;
				clock_gettime(CLOCK_MONOTONIC, &t);
				el = (int64_t)t.tv_sec * 1000000000LL
				   + t.tv_nsec - t0;
				if (el > spin_us * 1000LL) {
					charsiu_spin_lost++;
					charsiu_spin_lost_us += el / 1000;
					break;
				}
			}
		}
	}
	req.timeout_ns = timeout_ns;
	/*
	 * EINTR here is a signal, not a failure, and the deadline has to be
	 * carried across the retry rather than restarted or a slow job can wait
	 * forever in a loop that keeps resetting its own timeout.
	 */
	while (prep_ioctl(dev, &req, bo)) {
		if (errno != EINTR)
			return -errno;
	}
	return 0;
}

int charsiu_bo_prep(struct charsiu_device *dev, struct charsiu_bo *bo,
		    int64_t timeout_ns)
{
	uint64_t t0;
	int r;

	if (!dev->stats)
		return bo_prep(dev, bo, timeout_ns);
	t0 = mono_ns();
	r = bo_prep(dev, bo, timeout_ns);
	ST_ADD(dev, wait_ns, mono_ns() - t0);
	ST_ADD(dev, waits, 1);
	return r;
}

/*
 * WHETHER THE SPIN EVER WON, BECAUSE OTHERWISE A NULL RESULT HAS TWO
 * READINGS AND THIS TREE HAS PAID FOR THAT FOUR TIMES IN ONE NIGHT.
 *
 * CHARSIU_NPU_SPIN_US polls before falling back to the blocking wait. If a
 * sweep of it comes back flat, that is either "the wakeup costs nothing" or
 * "every poll timed out and every arm took the blocking path anyway" -- and
 * those call for opposite next moves. The counters separate them: tries is
 * how often the poll was entered, won is how often it returned without ever
 * blocking, and the two microsecond totals say how long each outcome took, so
 * a spin that wins at 300 us but is set to 75 shows up as lost with a mean
 * near 75 rather than as nothing.
 */
unsigned long charsiu_spin_tries, charsiu_spin_won, charsiu_spin_lost;
unsigned long charsiu_spin_won_us, charsiu_spin_lost_us;

void charsiu_spin_report(void)
{
	if (!charsiu_spin_tries)
		return;
	fprintf(stderr,
		"charsiu spin: %lu polls, %lu won without blocking (%.0f%%, "
		"mean %.0f us), %lu fell back (mean %.0f us of polling before "
		"they did)\n",
		charsiu_spin_tries, charsiu_spin_won,
		100.0 * charsiu_spin_won / charsiu_spin_tries,
		charsiu_spin_won ? (double)charsiu_spin_won_us / charsiu_spin_won : 0.0,
		charsiu_spin_lost,
		charsiu_spin_lost ? (double)charsiu_spin_lost_us / charsiu_spin_lost : 0.0);
}

/*
 * ONE POLL AND NOTHING ELSE: 0 when every fence on the buffer has signalled
 * (and the CPU now owns it, as after charsiu_bo_prep), -EBUSY while one has
 * not. For the decode call profiler, which needs to see WHEN each core's job
 * finished rather than when the waiter got round to asking.
 */
int charsiu_bo_poll(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	struct drm_rocket_prep_bo req = { 0 };
	uint64_t t0 = dev->stats ? mono_ns() : 0;
	int r;

	req.handle = bo->handle;
	req.timeout_ns = 1;	/* long past: a poll */
	r = prep_ioctl(dev, &req, bo) ? -errno : 0;
	if (dev->stats) {
		ST_ADD(dev, poll_ns, mono_ns() - t0);
		ST_ADD(dev, polls, 1);
		if (r == -EBUSY)
			ST_ADD(dev, poll_busy, 1);
	}
	return r;
}

int charsiu_bo_fini(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	struct drm_rocket_fini_bo req = { 0 };
	uint64_t t0 = dev->stats ? mono_ns() : 0;
	int r;

	req.handle = bo->handle;
	r = ioctl(dev->fd, DRM_IOCTL_ROCKET_FINI_BO, &req) ? -errno : 0;
	if (dev->stats) {
		ST_ADD(dev, fini_ns, mono_ns() - t0);
		ST_ADD(dev, finis, 1);
		ST_ADD(dev, fini_bytes, bo->size);
	}
	return r;
}

/*
 * THE TWO AXES OF BATCHING, and why this takes a list rather than one stream.
 *
 * A submit carries jobs and a job carries tasks, and they are not the same
 * lever. Tasks inside one job are CHAINED on a single core: the program counter
 * walks them without the driver being asked again, which is the thing the
 * PC_TASK_CON field layout work in the driver repository had to fix before it
 * worked at all. Jobs are what the scheduler can hand to different cores.
 *
 * This matters more here than anywhere else in charsiu. A projection at M = 1
 * with K = 2048 and N = 1024 is about 4 MOP, which at this hardware's rated 6
 * TOPS is under a microsecond of arithmetic. Anything measurable around it is
 * dispatch, so the interesting number is not how fast one submit is, it is what
 * the SECOND task in the same submit costs. The RK3588 stacks concluded a single
 * row matmul belongs on the CPU; if that is true here it will be visible as a
 * per submit floor that batching cannot get under.
 */
int charsiu_submit_jobs(struct charsiu_device *dev,
			const struct charsiu_joblist *jobs, unsigned job_count)
{
	struct drm_rocket_submit submit = { 0 };
	struct drm_rocket_job *kj;
	struct drm_rocket_task *kt;
	unsigned total = 0, i, t, at = 0;
	int ret = 0;

	if (!dev || !jobs || !job_count)
		return -EINVAL;
	for (i = 0; i < job_count; i++)
		total += jobs[i].task_count;
	if (!total)
		return -EINVAL;

	/*
	 * ON THE STACK WHEN IT FITS. Decode submits one job of one to ten
	 * tasks twice a call, 226 times a token, and two callocs and two frees
	 * each were the only allocations left on that path.
	 */
	struct drm_rocket_job kj_s[2];
	struct drm_rocket_task kt_s[32];
	int heap = job_count > 2 || total > 32;

	if (heap) {
		kj = calloc(job_count, sizeof(*kj));
		kt = calloc(total, sizeof(*kt));
		if (!kj || !kt) {
			free(kj); free(kt);
			return -ENOMEM;
		}
	} else {
		memset(kj_s, 0, sizeof(kj_s));
		memset(kt_s, 0, sizeof(kt_s));
		kj = kj_s;
		kt = kt_s;
	}

	for (i = 0; i < job_count; i++) {
		kj[i].tasks = (uint64_t)(uintptr_t)(kt + at);
		kj[i].task_count = jobs[i].task_count;
		kj[i].task_struct_size = sizeof(*kt);
		kj[i].in_bo_handles = (uint64_t)(uintptr_t)jobs[i].in_handles;
		kj[i].in_bo_handle_count = jobs[i].in_count;
		kj[i].out_bo_handles = (uint64_t)(uintptr_t)jobs[i].out_handles;
		kj[i].out_bo_handle_count = jobs[i].out_count;

		/*
		 * struct charsiu_task carries regcmd as a uint32_t already,
		 * which is the whole of the range check: the field the driver
		 * takes is 32 bits because the program counter fetches from a
		 * 32 bit IOVA window per fd. The narrowing happens where a
		 * dma_address is turned into one, in charsiu_submit below and
		 * in whatever builds a task list.
		 */
		for (t = 0; t < jobs[i].task_count; t++, at++) {
			kt[at].regcmd = jobs[i].tasks[t].regcmd;
			kt[at].regcmd_count = jobs[i].tasks[t].regcmd_count;
		}
	}

	submit.jobs = (uint64_t)(uintptr_t)kj;
	submit.job_count = job_count;
	submit.job_struct_size = sizeof(*kj);
	/* DRM_ROCKET_SUBMIT_CHAINED, in what older headers call reserved: a
	 * kernel without it answers EINVAL */
	submit.reserved = jobs[0].chained && jobs[0].task_count > 1 ? 1 : 0;
	if (dev->stats) {
		uint64_t t0 = mono_ns();

		if (ioctl(dev->fd, DRM_IOCTL_ROCKET_SUBMIT, &submit))
			ret = -errno;
		ST_ADD(dev, submit_ns, mono_ns() - t0);
		ST_ADD(dev, submits, 1);
		ST_ADD(dev, jobs, job_count);
		ST_ADD(dev, tasks, total);
	} else if (ioctl(dev->fd, DRM_IOCTL_ROCKET_SUBMIT, &submit)) {
		ret = -errno;
	}
	if (heap) {
		free(kj);
		free(kt);
	}
	return ret;
}

int charsiu_submit(struct charsiu_device *dev, const struct charsiu_bo *regcmd,
		   unsigned regcmd_count, const uint32_t *in_handles,
		   unsigned in_count, const uint32_t *out_handles,
		   unsigned out_count)
{
	struct charsiu_task task;
	struct charsiu_joblist job = { 0 };

	if (regcmd->dma_address >> 32)
		return -ERANGE;

	task.regcmd = (uint32_t)regcmd->dma_address;
	task.regcmd_count = regcmd_count;

	job.tasks = &task;
	job.task_count = 1;
	job.in_handles = in_handles;
	job.in_count = in_count;
	job.out_handles = out_handles;
	job.out_count = out_count;

	return charsiu_submit_jobs(dev, &job, 1);
}
