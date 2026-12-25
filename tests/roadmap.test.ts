import { describe, expect, it } from 'vitest';
import { lessons } from '../src/lessons/index.ts';
import { files, load, markdown, problems, stale, type Lecture, type Repo, type Roadmap } from '../tools/roadmap/check.ts';

const root = new URL('..', import.meta.url).pathname.replace(/\/$/, '');

describe('the roadmap', () => {
  const roadmap = load(root);
  it('keeps its rules', () => expect(problems(roadmap, { lessons, ...files(root) })).toEqual([]));
  it('matches ROADMAP.md (npm run roadmap)', () => expect(files(root).read('ROADMAP.md')).toBe(markdown(roadmap)));
});

/** The rules themselves, on a made-up roadmap: each way of breaking it is noticed. */
describe('roadmap rules', () => {
  const lecture = (id: string, more: Partial<Lecture> = {}): Lecture => ({ id, title: id, can: '', needs: [], status: 'planned', ...more });
  const made = (lectures: Lecture[], topics: Roadmap['topics'] = []): Roadmap => ({ series: [{ n: 1, title: 'a', can: '' }, { n: 2, title: 'b', can: '' }], lectures, topics });
  const repo = (held: Record<string, string> = {}, listed: string[] = [], entries: Repo['lessons'] = []): Repo => ({ lessons: entries, read: (p) => held[p], list: () => listed });
  const done = lecture('2.1', { status: 'checked', lesson: 'x', lab: 'labs/2.1', verified: '2026-01-01' });
  const full = { 'scripts/12-x.md': '', 'labs/2.1/README.md': '## Exercise\n## Expected output' };

  it('passes a finished lecture with a script and a lab', () => expect(problems(made([done]), repo(full, ['run.py'], [{ n: 12, id: 'x' }]))).toEqual([]));
  it.each([
    ['a topic with no home', made([], [{ name: 't', source: 's' }]), repo(), 'exactly one of'],
    ['a topic pointing nowhere', made([], [{ name: 't', source: 's', lecture: '2.9' }]), repo(), 'does not exist'],
    ['a missing prerequisite', made([lecture('1.1', { needs: ['1.0'] })]), repo(), 'does not exist'],
    ['a prerequisite that comes later', made([lecture('1.0', { needs: ['1.1'] }), lecture('1.1')]), repo(), 'comes later'],
    ['a lecture listed twice', made([lecture('1.0'), lecture('1.0')]), repo(), 'twice'],
    ['a lecture that is not on the roadmap', made([]), repo({}, [], [{ n: 1, id: 'x' }]), 'not on the roadmap'],
    ['a lecture used by two entries', made([lecture('1.0', { lesson: 'x' }), lecture('1.1', { lesson: 'x' })]), repo(), 'shares the lecture'],
    ['a verified that is not a date', made([lecture('1.0', { verified: 'soon' })]), repo(), 'not a date'],
    ['a day that does not exist', made([lecture('1.0', { verified: '2026-02-31' })]), repo(), 'not a date'],
    ['finished with no lecture', made([done]), repo(full, ['run.py']), 'no lecture'],
    ['finished with no script', made([done]), repo({ 'labs/2.1/README.md': full['labs/2.1/README.md'] }, ['run.py'], [{ n: 12, id: 'x' }]), 'no script'],
    ['finished with no lab', made([done]), repo({ 'scripts/12-x.md': '' }, [], [{ n: 12, id: 'x' }]), 'no lab'],
    ['a lab with no exercise', made([done]), repo({ ...full, 'labs/2.1/README.md': '## Expected output' }, ['run.py'], [{ n: 12, id: 'x' }]), '## Exercise'],
    ['a lab with no code', made([done]), repo(full, [], [{ n: 12, id: 'x' }]), 'no Python'],
  ])('notices %s', (_, roadmap, held, words) => expect(problems(roadmap, held).join('\n')).toContain(words));

  it('lets series 5 be reached without training a model', () => {
    const all = load(root).lectures, needed = new Set<string>();
    const walk = (id: string): void => { for (const n of all.find((l) => l.id === id)!.needs) if (!needed.has(n)) { needed.add(n); walk(n); } };
    walk('5.6');
    expect([...needed].filter((id) => /^[34]\./.test(id))).toEqual([]);
  });
  it('lists a lecture not verified for 90 days', () => {
    expect(stale(made([done]), new Date('2026-03-01'))).toEqual([]);
    expect(stale(made([done]), new Date('2026-06-01'))).toEqual([done]);
  });
});
