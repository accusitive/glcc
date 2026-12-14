#include "cmd.h"

#include <skd_except.h>

#define EXCEPT_DEPTH 1000
#define EXCEPT_RUNS  10000

typedef struct ExceptRun ExceptRun;

struct ExceptRun {
	const SKDExceptHandling* handling;
	SKDExcept                outer;
	SKDExcept                inner;
	SKDUint32                depth;
	SKDUint32                reached;
	SKDBool                  inner_done;
};

static void except_none(void* udata) {
	ExceptRun* const run = (ExceptRun*)udata;
	run->reached++;
}

static void except_recurse(ExceptRun* run, SKDUint32 depth, SKDExcept* env) {
	run->reached = depth;
	if (depth == run->depth) {
		run->handling->raise(env);
	} else {
		except_recurse(run, depth + 1, env);
	}
}

static void except_raise_deep(void* udata) {
	ExceptRun* const run = (ExceptRun*)udata;
	except_recurse(run, 0, &run->outer);
}

static void except_raise_inner(void* udata) {
	ExceptRun* const run = (ExceptRun*)udata;
	run->handling->raise(&run->inner);
}

static void except_raise_outer(void* udata) {
	ExceptRun* const run = (ExceptRun*)udata;
	run->handling->raise(&run->outer);
}

static void except_nest(void* udata) {
	ExceptRun* const run = (ExceptRun*)udata;
	run->inner_done = !run->handling->execute(&run->inner, except_raise_inner, run);
	run->reached++;
}

static void except_nest_out(void* udata) {
	ExceptRun* const run = (ExceptRun*)udata;
	run->handling->execute(&run->inner, except_raise_outer, run);
	run->reached++;
}

static SKDBool except_test(Suite* suite) {
	ExceptRun run;
	SKDUint64 sum = 0;
	skd_memory_fill(&run, 0, sizeof run);
	run.handling = skd_except_builtin();
	if (!run.handling) {
		return true;
	} else if (!run.handling->execute(&run.outer, except_none, &run) || run.reached != 1) {
		return suite_fail(suite, "a run without a raise did not return normally");
	}
	run.depth = EXCEPT_DEPTH;
	if (run.handling->execute(&run.outer, except_raise_deep, &run) || run.reached != EXCEPT_DEPTH) {
		return suite_fail(suite, "a raise {} calls deep did not unwind", EXCEPT_DEPTH);
	}
	run.reached = 0;
	if (!run.handling->execute(&run.outer, except_nest, &run) || !run.inner_done
	 || run.reached != 1)
	{
		return suite_fail(suite, "a raise to an inner run reached the outer one");
	}
	run.reached = 0;
	if (run.handling->execute(&run.outer, except_nest_out, &run) || run.reached != 0) {
		return suite_fail(suite, "a raise to an outer run stopped at the inner one");
	}
	for (SKDUint32 i = 0; i < EXCEPT_RUNS; i++) {
		run.depth = i % 16;
		sum += run.handling->execute(&run.outer, except_raise_deep, &run) ? 0 : i;
	}
	return sum == (SKDUint64)EXCEPT_RUNS * (EXCEPT_RUNS - 1) / 2
	    || suite_fail(suite, "{} runs that raise lost state between them", EXCEPT_RUNS);
}

const Cmd CMD_EXCEPT = { SKD_STRING_INIT("except"), except_test };
