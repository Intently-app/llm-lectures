/** `npm run roadmap`: checks the roadmap, writes ROADMAP.md, and lists lectures due for another look. */
import { writeFileSync } from 'node:fs';
import { lessons } from '../src/lessons/index.ts';
import { files, load, markdown, problems, stale } from './roadmap/check.ts';

const root = new URL('..', import.meta.url).pathname.replace(/\/$/, '');
const roadmap = load(root);
const found = problems(roadmap, { lessons, ...files(root) });
if (found.length) {
  console.error(found.join('\n'));
  process.exit(1);
}
writeFileSync(`${root}/ROADMAP.md`, markdown(roadmap));
const due = stale(roadmap, new Date());
console.log(due.length ? `Verify again (older than 90 days):\n${due.map((l) => `  ${l.id} ${l.title}, ${l.verified}`).join('\n')}` : 'Nothing is due for another look.');
