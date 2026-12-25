/** The rules of the roadmap (roadmap/PROCESS.md), and ROADMAP.md made from the two data files. */
import { existsSync, readdirSync, readFileSync } from 'node:fs';

export const STATUSES = ['planned', 'building', 'checked', 'published'] as const;
export interface Series { n: number; title: string; can: string }
export interface Lecture {
  id: string; title: string; can: string; needs: string[]; status: (typeof STATUSES)[number];
  lesson?: string; lab?: string; issue?: number; verified?: string;
}
export interface Topic { name: string; source: string; lecture?: string; backlog?: string; out?: string }
export interface Roadmap { series: Series[]; lectures: Lecture[]; topics: Topic[] }
/** What the repository holds, so the rules can be tried on made-up contents. */
export interface Repo {
  lessons: { n: number; id: string }[];
  read: (path: string) => string | undefined;
  list: (folder: string) => string[];
}

export function load(root: string): Roadmap {
  const json = (file: string) => JSON.parse(readFileSync(`${root}/roadmap/${file}`, 'utf8'));
  return { ...json('roadmap.json'), ...json('topics.json') };
}

export const files = (root: string): Omit<Repo, 'lessons'> => ({
  read: (path) => (existsSync(`${root}/${path}`) ? readFileSync(`${root}/${path}`, 'utf8') : undefined),
  list: (folder) => (existsSync(`${root}/${folder}`) ? readdirSync(`${root}/${folder}`) : []),
});

const finished = (l: Lecture) => l.status === 'checked' || l.status === 'published';
/** `1.12` → [1, 12]; a trend episode, `new.3`, has no series number. */
const parts = (id: string) => id.split('.').map(Number);

export function problems({ series, lectures, topics }: Roadmap, repo: Repo): string[] {
  const found: string[] = [], seen = new Set<string>();
  const ids = new Set(lectures.map((l) => l.id));
  for (const l of lectures) {
    const bad = (why: string) => found.push(`${l.id}: ${why}`);
    const [s] = parts(l.id);
    if (seen.has(l.id)) bad('listed twice');
    if (!/^(\d+|new)\.\d+$/.test(l.id)) bad('the id is not like 2.3 or new.1');
    else if (!l.id.startsWith('new.') && !series.some((x) => x.n === s)) bad('its series is not listed');
    if (!STATUSES.includes(l.status)) bad(`unknown status ${l.status}`);
    for (const need of l.needs) {
      if (!ids.has(need)) bad(`needs ${need}, which does not exist`);
      // A lecture of an earlier series may be listed anywhere above; only the order of recording has to hold.
      else if (!seen.has(need)) bad(`needs ${need}, which comes later`);
    }
    seen.add(l.id);
    if (l.lesson && lectures.some((o) => o !== l && o.lesson === l.lesson)) bad(`shares the lecture "${l.lesson}" with another entry`);
    if (l.verified && !(/^\d{4}-\d{2}-\d{2}$/.test(l.verified) && !Number.isNaN(Date.parse(l.verified)) && new Date(l.verified).toISOString().startsWith(l.verified))) bad('verified is not a date like 2026-12-25');
    if (!finished(l)) continue;
    const entry = repo.lessons.find((x) => x.id === l.lesson);
    if (!entry) bad('finished, but has no lecture in src/lessons/index.ts');
    else if (repo.read(`scripts/${String(entry.n).padStart(2, '0')}-${entry.id}.md`) === undefined) bad('finished, but has no script');
    if (s === 1) continue; // Series 1 explains; it has no lab.
    if (!l.verified) bad('finished, but has no date it was last verified');
    const readme = l.lab && repo.read(`${l.lab}/README.md`);
    if (!readme) bad('finished, but has no lab with a README.md');
    else {
      for (const heading of ['## Exercise', '## Expected output']) if (!readme.includes(heading)) bad(`its lab README has no "${heading}"`);
      if (!repo.list(l.lab!).some((f) => f.endsWith('.py'))) bad('its lab has no Python file');
    }
  }
  for (const entry of repo.lessons) if (!lectures.some((l) => l.lesson === entry.id)) found.push(`lecture "${entry.id}" is not on the roadmap`);
  for (const t of topics) {
    const homes = [t.lecture, t.backlog, t.out].filter(Boolean).length;
    if (homes !== 1) found.push(`topic "${t.name}": needs exactly one of lecture, backlog or out`);
    else if (t.lecture && !ids.has(t.lecture)) found.push(`topic "${t.name}": lecture ${t.lecture} does not exist`);
  }
  return found;
}

/** Finished lectures not verified for more than `days`: models and tools move on. */
export function stale({ lectures }: Roadmap, today: Date, days = 90): Lecture[] {
  return lectures.filter((l) => finished(l) && l.verified && (today.getTime() - Date.parse(l.verified)) / 86_400_000 > days);
}

export function markdown({ series, lectures, topics }: Roadmap): string {
  const issue = (n: number) => `[#${n}](https://github.com/Intently-app/llm-lectures/issues/${n})`;
  const row = (l: Lecture) => {
    const covers = topics.filter((t) => t.lecture === l.id).map((t) => t.name).join('; ');
    return `| ${l.id} | ${l.title}${l.issue ? ` (${issue(l.issue)})` : ''} | ${l.can} | ${l.needs.join(', ') || '—'} | ${covers || '—'} | ${l.status} |`;
  };
  const table = (rows: Lecture[]) => `| Id | Lecture | After it you can | First watch | Topics | Status |\n|---|---|---|---|---|---|\n${rows.map(row).join('\n')}`;
  const count = (rows: Lecture[]) => `${rows.filter(finished).length} of ${rows.length} finished`;
  const blocks = series.map((s) => {
    const rows = lectures.filter((l) => l.id.startsWith(`${s.n}.`));
    return `## Series ${s.n}: ${s.title}\n\nAfterwards you can ${s.can}. ${count(rows)}.\n\n${table(rows)}\n`;
  });
  const episodes = lectures.filter((l) => l.id.startsWith('new.'));
  const listed = (key: 'backlog' | 'out') => topics.filter((t) => t[key]).map((t) => `- **${t.name}:** ${t[key]}`).join('\n');
  return `# Roadmap: from how a language model works to running your own

Made from \`roadmap/\` by \`npm run roadmap\`: do not edit this file. How lectures and new ideas get on it, and what
"finished" means, is in [roadmap/PROCESS.md](roadmap/PROCESS.md).

${count(lectures)}. **planned** → **building** → **checked** (merged after an independent check) → **published** (the
video is out).

${blocks.join('\n')}
## New ideas

${episodes.length ? table(episodes) : 'No episodes yet. Ideas wait as issues labelled [watch](https://github.com/Intently-app/llm-lectures/labels/watch).'}

## Backlog

${listed('backlog')}

## Left out on purpose

${listed('out')}

The topic list was drawn from [Stanford CS336](https://cs336.stanford.edu) (Spring 2026) and
[mlabonne/llm-course](https://github.com/mlabonne/llm-course), read on 2026-12-25.
`;
}
