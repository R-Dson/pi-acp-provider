import assert from "node:assert/strict";

/** Resolves once `condition` holds, checking every 10 ms; fails once `ms` of wall-clock time have passed. */
export async function until(condition: () => boolean, what: string, ms = 5000): Promise<void> {
	const deadline = Date.now() + ms;
	while (!condition()) {
		if (Date.now() >= deadline) assert.fail(`timed out after ${ms}ms waiting for ${what}`);
		await new Promise((resolve) => setTimeout(resolve, 10));
	}
}

/** Resolves with `promise`'s value; fails once `ms` of wall-clock time have passed without it. */
export async function within<T>(promise: Promise<T>, what: string, ms = 5000): Promise<T> {
	let timer: NodeJS.Timeout | undefined;
	const deadline = new Promise<never>((_, reject) => {
		timer = setTimeout(() => reject(new assert.AssertionError({ message: `timed out after ${ms}ms waiting for ${what}` })), ms);
	});
	try {
		return await Promise.race([promise, deadline]);
	} finally {
		clearTimeout(timer);
	}
}
