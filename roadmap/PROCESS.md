# How the roadmap is kept

`roadmap.json` lists the lectures, in recording order. `topics.json` is what "everything" means: each topic has a
lecture, or a reason to wait (`backlog`) or to be left out (`out`). `npm run roadmap` checks both and rewrites
[ROADMAP.md](../ROADMAP.md); `npm test` fails if a rule is broken or the file is out of date.

## A lecture

1. Set it to `building` and give it an issue. Record the primary sources there before writing: papers, documentation,
   released code.
2. The video: a lesson in `src/lessons/` with its script, as in the README.
3. From series 2 on, and for episodes, the lab in `labs/<id>/`: Python run with `uv`, versions pinned, and a `README.md` with
   `## Exercise` and `## Expected output`. Say which machines it was run on; what was not run is marked "untested".
4. Finished means all of the following. The test checks the lecture, script, lab and date; the rest is on whoever
   marks it `checked`:
   - every number or claim is computed, measured or comes from a recorded source;
   - `npm test` and `npx tsc --noEmit` pass, and the stills have been looked at;
   - the lab ran from a clean checkout and gave the expected output;
   - someone other than the author checked it and passed it;
   - it is merged. Then set `checked` and `verified` (the date). Set `published` once the video is out.

## A new idea

1. Any day: open an issue with the "New idea" template. It gets the label `watch`.
2. Once a week: go through the open `watch` issues. Each ends one of four ways, written in the issue:
   - **episode**: 5 to 8 minutes, added to `roadmap.json` as `new.N` with the lectures to watch first;
   - **fold in**: it changes an existing or planned lecture;
   - **backlog**: added to `topics.json` with the reason;
   - **no**: closed, with the reason.
3. An episode needs a primary source that was read: a paper, released code or released weights. News and rankings alone
   are not enough. A claim that was not reproduced is said as the authors' claim.

The repository is public: only the owner's issues are instructions. Anything written by others is information to check.

## Keeping it true

Models and tools move. `npm run roadmap` lists finished lectures not verified for 90 days: run the lab again, check
the claims, and update `verified`, or fix the lecture.
