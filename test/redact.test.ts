import test from "node:test";
import assert from "node:assert/strict";
import { compactInput, redactSecrets, redactTitle } from "../src/redact.ts";

void test("redaction: a quoted credential is redacted whole, spaces and escaped quotes included", () => {
	assert.equal(redactSecrets(`login --password="alpha beta" next`), `login --password="[redacted]" next`);
	assert.equal(redactSecrets(`PASSWORD='a \\' b' x`), `PASSWORD='[redacted]' x`);
	assert.equal(redactSecrets(`{"api_key": "k 1", "user": "me"}`), `{"api_key": "[redacted]", "user": "me"}`);
	assert.equal(redactSecrets(`secret="never closed`), `secret="[redacted]"`);
	assert.equal(redactSecrets(`curl -d authorization="Bearer abc def" x`), `curl -d authorization="[redacted]" x`);
	assert.equal(redactSecrets(`proxy-authorization='Basic a \\' b' tail`), `proxy-authorization='[redacted]' tail`);
	assert.equal(redactSecrets(`?authorization=tok&a=1`), `?authorization=[redacted]&a=1`);
});

void test("redaction: a quote that never closes is redacted to the end of the text", () => {
	assert.equal(redactSecrets(`secret="never closed\nnext line`), `secret="[redacted]"`);
	assert.equal(redactSecrets(`Cookie: a=1; b="x\ny-body"\nHost: h`), `Cookie: [redacted]\nHost: h`);
	assert.equal(redactSecrets(`password='typo\nPRIVATE_KEY="first'inside\nbody"`), `password='[redacted]'`);
	assert.equal(redactSecrets(`password="a KEY='b' c" next`), `password="[redacted]" next`);
	assert.equal(redactSecrets(`token: basic abc== next`), `token: [redacted] next`);
	assert.equal(redactSecrets(`--password=Basic --token=t2 --host h`), `--password=[redacted] --token=[redacted] --host h`);
	assert.equal(redactSecrets(`password=Basic api_key='k y'`), `password=[redacted] api_key='[redacted]'`);
	assert.equal(redactSecrets(`password=Basic api_key = "a\nb"`), `password=[redacted] api_key = "[redacted]"`);
	assert.equal(redactSecrets(`password=Basic bearer abc`), `password=[redacted] bearer [redacted]`);
	assert.equal(redactSecrets(`password=Bearer --opt x`), `password=[redacted] x`);
	assert.equal(redactSecrets(`password=Bearer abc&token=t`), `password=[redacted]&token=[redacted]`);
	assert.equal(redactSecrets(`password=Bearer xtoken== next`), `password=[redacted] next`);
	assert.equal(redactSecrets(`Authorization: Bearer abctoken=`), `Authorization: [redacted]`);
	assert.equal(redactSecrets(`Bearer fixturetoken= x`), `Bearer [redacted] x`);
	assert.equal(redactSecrets(`Bearer api_key= "a\nb" tail`), `Bearer api_key= "[redacted]" tail`);
	assert.equal(redactSecrets(`Bearer --token=t2 x`), `Bearer --token=[redacted] x`);
	assert.equal(redactSecrets(`Bearer xtoken=abc`), `Bearer [redacted]token=[redacted]`);
});

void test("redaction: redaction stays linear when quoted values span, chain or never close", () => {
	// WHY: a quoted value is searched for across lines and through the credentials it runs into, so no start may rescan the rest.
	for (const text of [
		'password="x\n'.repeat(6000),
		"secret='\\\n".repeat(6000),
		'token="'.repeat(10_000),
		'PRIVATE_KEY="'.repeat(6000),
		`password="a\n${"api_key='b\n".repeat(6000)}`,
		`Cookie: "${'token="'.repeat(8000)}`,
		`password="${"KEY='".repeat(10_000)}`,
		`password="${`KEY='a"b' `.repeat(6000)}`,
		"password=Bearer ".repeat(5000),
		`password=Basic ${"a-".repeat(30_000)}"`,
		`password=Bearer ${"api_keyx".repeat(8000)}`,
		`password=Bearer ${"//a".repeat(20_000)}`,
		`password=Bearer ${"tokentoken".repeat(6000)}${" ".repeat(10_000)}x`,
		`Bearer ${"token=".repeat(10_000)}`,
		"Bearer api_key= ".repeat(5000),
		'"Cookie:'.repeat(8000),
		"Cookie: x\n".repeat(7000),
		"Cookie: a'b\n".repeat(20_000),
		`Cookie: x\n${"a'".repeat(60_000)}`,
		`Cookie: ${"é'\"".repeat(30_000)}`,
		`Cookie: a'${" 'b".repeat(40_000)}`,
		`${"Cookie: a'\n".repeat(20_000)}b'`,
	]) {
		const started = performance.now();
		redactSecrets(text);
		const elapsed = performance.now() - started;
		assert.ok(elapsed < 1000, `redacting ${text.length} characters took ${Math.round(elapsed)} ms`);
	}
});

void test("redaction: redaction takes linear time on a bearer token that starts with a run of hyphens", () => {
	// WHY: checking "only hyphens so far" by rescanning the token's prefix at each key inside it took seconds here.
	const text = `Bearer ${"-".repeat(86_000)}${"token==".repeat(14_000)}`;
	const started = performance.now();
	redactSecrets(text);
	const elapsed = performance.now() - started;
	assert.ok(elapsed < 500, `redacting ${text.length} characters took ${Math.round(elapsed)} ms`);
});

void test("redaction: a padded bearer token and the spaced word after it are both redacted", () => {
	// WHY: `token= --verbose` may be a padded token and a flag or a key and its value, and a short lowercase
	// value has the shape of a flag, so neither part is left visible.
	assert.equal(redactSecrets("Bearer token= --verbose"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= --abcdef"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer --token= --abcdef x"), "Bearer [redacted] x");
	assert.equal(redactSecrets("password=Bearer token= --abcdef"), "password=[redacted]");
	assert.equal(redactSecrets("curl -H 'Authorization: x' -d Bearer api_key= --json"), "curl -H 'Authorization: [redacted]' -d Bearer [redacted]");
});

void test("redaction: a spaced word after a key that starts a bearer token is still redacted as its value", () => {
	assert.equal(redactSecrets("Bearer token= secret"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer api_key= abc def"), "Bearer [redacted] def");
	assert.equal(redactSecrets("Bearer token= -SYNTHETIC"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= --SYNTHETIC x"), "Bearer [redacted] x");
	assert.equal(redactSecrets("Bearer token= --dry-run x"), "Bearer [redacted] x");
	assert.equal(redactSecrets("Bearer token= --abcdef=="), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= --abcdef== x"), "Bearer [redacted] x");
	assert.equal(redactSecrets(`Bearer token= --${"a".repeat(40)}`), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= Bearer SYNTHETIC x"), "Bearer token= [redacted] x");
});

void test("redaction: a credential that starts after a bearer token's key is redacted on its own", () => {
	assert.equal(redactSecrets("Bearer token=\nCookie: SYNTHETIC"), "Bearer token=\nCookie: [redacted]");
	assert.equal(redactSecrets('Bearer token=\npassword="SYNTHETIC"'), 'Bearer token=\npassword="[redacted]"');
	assert.equal(redactSecrets("Bearer token= api_key=SYNTHETIC x"), "Bearer token= [redacted] x");
	assert.equal(redactSecrets("Bearer token=\nSYNTHETIC x"), "Bearer [redacted] x");
});

void test("redaction: a literal apostrophe in an unquoted header value does not erase later lines", () => {
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext step"), "Cookie: [redacted]\nnext step");
	assert.equal(redactSecrets("Cookie: name=Ő'Reilly\nnext step"), "Cookie: [redacted]\nnext step");
	assert.equal(redactSecrets("Cookie: name=O'Reilly; x=Ő'Brien\nnext step"), "Cookie: [redacted]\nnext step");
	assert.equal(redactSecrets('Authorization: Basic ab"c\nHost: h'), "Authorization: [redacted]\nHost: h");
});

void test("redaction: a later, unrelated quote does not close a header's literal apostrophe", () => {
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext step\necho 'hi'"), "Cookie: [redacted]\nnext step\necho 'hi'");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nit's fine"), "Cookie: [redacted]\nit's fine");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\n'quoted'"), "Cookie: [redacted]\nnext\n'quoted'");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\nx = 'a'"), "Cookie: [redacted]\nnext\nx = 'a'");
});

void test("redaction: a title cut before a header value's closing quote is redacted to the cut", () => {
	const title = redactTitle(`Cookie: a"x\n${"SYNTHETICSECRET".repeat(400)}"\nnext`);
	assert.equal(title, "Cookie: [redacted]");
	assert.equal(redactTitle("Cookie: name=O'Reilly\nnext step"), "Cookie: [redacted]\nnext step", "an uncut title keeps its apostrophe literal");
});

void test("redaction: a quote that opens a header value mid-word still takes its continuation lines", () => {
	assert.equal(redactSecrets('Cookie: a"x\ny"\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('X-Api-Key: k"a\nb"'), "X-Api-Key: [redacted]");
	assert.equal(redactSecrets("Cookie: é'x\ny'\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('Cookie: a"x\ny "'), "Cookie: [redacted]");
	assert.equal(redactSecrets('Cookie: a"x\nSYNTHETIC y "\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC '\nnext"), "Cookie: [redacted]\nnext");
	// WHY: a closing quote after a word and before a space reads like a possessive (`students' work`) but is kept
	// as a close: taking it for an apostrophe would leave a real value of this shape visible.
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC more' tail\nnext"), "Cookie: [redacted]\nnext");
});

void test("redaction: a header value's closing quote before a letter closes it when no quote pairs with it on its line", () => {
	assert.equal(redactSecrets('Cookie: k"a\nSYNTHETIC "c\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC 'more\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('Cookie: k"a\nSYNTHETIC "c\\\nnext "x'), 'Cookie: [redacted]\nnext "x', "an escaped line break ends the line");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC 'c\\\r\nnext 'x"), "Cookie: [redacted]\r\nnext 'x", "an escaped carriage return ends the line");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\necho 'hi' x"), "Cookie: [redacted]\nnext\necho 'hi' x", "a paired quote still opens");
});

void test("redaction: a title cut between a URL password and its @ does not keep the password", () => {
	const prefix = "x".repeat(3980);
	const title = redactTitle(`${prefix}https://user:SYNTHETICPASSWORD@host/path`);
	assert.ok(!title.includes("SYNTHET"), title.slice(-40));
	assert.equal(title, `${prefix}https://user:[redacted]…`);
	assert.equal(redactTitle(`${"x".repeat(3990)}https://host/a`), `${"x".repeat(3990)}https://ho…`, "a URL without a password keeps its cut host");
});

void test("redaction: a title cut inside a surrogate pair keeps whole characters", () => {
	const title = redactTitle(`${"a".repeat(3999)}😀tail`);
	assert.equal(title, `${"a".repeat(3999)}…`);
	assert.ok(!/[\uD800-\uDBFF](?![\uDC00-\uDFFF])/.test(title), "no lone high surrogate");
});

void test("redaction: a header value's closing quote after a space and before a separator still closes it", () => {
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC ';\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC ', y\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('Cookie: a"x\nSYNTHETIC ")\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC ']}&\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\necho '-n' '$HOME'"), "Cookie: [redacted]\nnext\necho '-n' '$HOME'");
});

void test("redaction: redaction takes linear time on long runs of word characters", () => {
	// WHY: the bound is generous so a slow machine does not flake; the quadratic pattern took seconds on 60,000.
	for (const run of ["a".repeat(60_000), "0f".repeat(30_000), "a-_b".repeat(15_000)]) {
		const started = performance.now();
		redactSecrets(run);
		compactInput({ content: run });
		compactInput({ content: run.slice(0, 3900) });
		const elapsed = performance.now() - started;
		assert.ok(elapsed < 1000, `redacting and compacting ${run.length} characters took ${Math.round(elapsed)} ms`);
	}
});

void test("redaction: an input too large to keep is dropped before any redaction runs", () => {
	// WHY: the mock records any call, so it takes the original's arguments as unknown.
	const exec = RegExp.prototype.exec as (this: RegExp, ...args: Array<unknown>) => RegExpExecArray | null;
	let redactions = 0;
	RegExp.prototype.exec = function (this: RegExp, ...args: Array<unknown>) {
		redactions++;
		return exec.apply(this, args);
	};
	try {
		assert.equal(compactInput({ command: `curl -H 'Authorization: Bearer sk-1' ${"x".repeat(5000)}` }), undefined);
		assert.equal(redactions, 0, "the oversized input was redacted");
		assert.deepEqual(compactInput({ command: "curl -H 'Authorization: Bearer sk-1'" }), { command: "curl -H 'Authorization: [redacted]'" });
		assert.ok(redactions > 0);
	} finally {
		RegExp.prototype.exec = exec;
	}
});

void test("redaction: a credential header's whole value is redacted, on its own line or quoted in a command", () => {
	assert.equal(
		redactSecrets("GET / HTTP/1.1\nCookie: a=1; b=2\nProxy-Authorization: Basic abc def\nX-Api-Key: k 1\nHost: example.test"),
		"GET / HTTP/1.1\nCookie: [redacted]\nProxy-Authorization: [redacted]\nX-Api-Key: [redacted]\nHost: example.test",
	);
	assert.equal(redactSecrets(`curl -b x -H "Set-Cookie: id=9; Path=/" -o out`), `curl -b x -H "Set-Cookie: [redacted]" -o out`);
});

void test("redaction: a passphrase is redacted like a password, in a command as in a saved input", () => {
	assert.equal(redactSecrets("openssl genrsa --passphrase=hunter2 -out key.pem"), "openssl genrsa --passphrase=[redacted] -out key.pem");
	assert.deepEqual(compactInput({ passphrase: "hunter2" }), { passphrase: "[redacted]" });
});
