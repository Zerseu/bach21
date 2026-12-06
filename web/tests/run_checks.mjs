// Runs the page's self-check (js/check.js) under Node.js, on a built page.
//
//     node web/tests/run_checks.mjs web/dist/bach/v/<fingerprint>
//
// The build runs this when Node.js is installed, and so do the tests (web/tests/test_web.py). It loads
// the built files from the disk instead of from a web server; everything else is what check.html does
// in a browser. Exit code 0 when every check passed.
import { readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const assets = resolve(process.argv[2] || '.');
const { runChecks } = await import(pathToFileURL(join(assets, 'js', 'check.js')).href);
const load = async (path) => {
  const bytes = await readFile(join(assets, ...path.split('/')));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
};
const say = (line, ok) => console.log(`${ok === true ? 'passed ' : ok === false ? 'FAILED ' : '       '} ${line}`);
const passed = await runChecks(load, say);
console.log(passed ? 'Everything works.' : 'Something does not work: see the lines marked FAILED.');
process.exit(passed ? 0 : 1);
