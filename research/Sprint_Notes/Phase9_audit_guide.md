# Phase 9 labelling guide: MEVID error audit and MEVA demo check

Written by Claude on the lab PC, 2026-12-01, for Abser, Raghib and Umar. Background: `REPORT_phase9.md` §0.4 (B3, the audit) and §0.6 F (the demo check).

Expected time:
- **Audit:** 160 tracklets, about 45–75 minutes per person.
- **Demo check:** 30 tracks, about 10 minutes for one person.

You can stop at any time and continue later: both tools save as you go.

## 1. Why we do this
- **Audit.** Phase 9 measured an error rate, but not its causes. The audit tells us **why** the final pipeline (WebFace4M, R2) gets identities wrong on real low-resolution faces. Two people label 120 wrong decisions and 40 correct ones as controls, each on their own. The tags give a taxonomy of error causes (pose, blur, gallery problems and so on), and Cohen's kappa between the two labellers shows how reliable each tag is.
- **Demo check.** On the MEVA demo clips, the pipeline gave 62 tracks a name. MEVA has no face-identity labels, so we cannot compute an accuracy. Instead, one person looks at 30 seeded identified tracks and says whether the face in the video looks like the check-in photo of the predicted person. This is reported as a **qualitative** check, never as an accuracy.

## 2. Rules (please read before starting)
1. **Label independently.** Do not discuss tracklets with the other labeller until both of you have finished. Agreement is only meaningful if the two sets of labels are independent.
2. **Do not look anything up.**
   - Do not open `outputs/video/mevid/audit/key.csv`; it says which photo is the true person.
   - Do not open the result tables while labelling.
   - The interface hides which photo is which on purpose.
3. **Label what you see, not what you think the system did.** You do not know whether a tracklet was right or wrong: 40 of the 160 are correct controls, mixed in at random.
4. **Several tags can apply** (audit). Tick every tag that applies. A tracklet with no tag ticked means "none of these applies".
5. **Images stay on the lab PC.** The faces are MEVID/MEVA images: no screenshots, no copying to phones, the Drive or chats. Only the small label CSV files leave the lab PC, through git.
6. **Use your own name** in the command (`abser`, `raghib`, `umar`), in lower case. Never edit or overwrite someone else's label file.

## 3. Before you start (lab PC)
- Log in on the lab PC and open a terminal in `D:\FYP_AUR_SUR`. In VS Code: Terminal, then New Terminal; the prompt should end in `FYP_AUR_SUR`.
- Nothing needs installing: the tools use the project's `envs\video` Python.
- Make the window big. The tool opens one window per item; if it does not appear in front, click it in the taskbar. **The window must have focus for the keys to work.** Keys typed into the terminal do nothing.

## 4. The audit tool (B3)

### Start it
```
envs\video\Scripts\python.exe scripts\mevid_audit.py --label <yourname>
```
For example: `envs\video\Scripts\python.exe scripts\mevid_audit.py --label raghib`

### What you see
- **Top row:**
  - **5 face crops** from one MEVID tracklet: the same person walking past a surveillance camera, evenly spaced over the tracklet. These are small real faces, enlarged, so they look soft.
  - **Photo A and photo B:** two check-in photos (high resolution, taken when the actors registered). **One is the true person, the other is the person the system predicted.** The order is random. When the system was right (one of the 40 controls), A and B are the same person, and the same photo appears twice. Label the probe faces as usual; `look alike` does not apply then.
- **Bottom panel:**
  - the header: your name, the audit id (`A000`…`A159`) and your progress (`12/160`);
  - the 10 tags with their key; a ticked tag shows `[x]` in yellow;
  - the key reminder.

### Keys
| Key | Action |
|---|---|
| `1`–`9`, `0` | Tick or untick the tag with that number (press again to untick) |
| `Enter` or `Space` | Done with this tracklet: the ticks are **saved**, and the next tracklet opens |
| `b` | Back one tracklet (its saved ticks are shown again; change them and press Enter) |
| `q` | Save and quit. Ticks on the current tracklet are **not** saved unless you pressed Enter first |

When you restart with the same name, it opens at the first tracklet you have not done.

### The tags: what each means
Judge the **probe faces** (the 5 crops) unless the tag is about the photos.

| Key | Tag | Tick it when… | Do not tick it when… |
|---|---|---|---|
| 1 | not face or back | Most of the 5 crops are not a usable face: the back of the head, hair only, a hat from above, a body part, a background object | Only one crop of five is bad and the rest show a face |
| 2 | profile | The face is turned so far that one eye is hidden or nearly hidden (more than about 45°), in most crops | The head is only slightly turned and both eyes are visible |
| 3 | blur | The crops are smeared (motion or focus blur) beyond normal low resolution: edges are doubled or streaked | The face is just small and soft but not smeared (that is **tiny**) |
| 4 | occlusion | Something covers part of the face in most crops: a hand, phone, mask, scarf, another person, a door frame, a large hat brim | Glasses (normal glasses are not occlusion) |
| 5 | low light or ir | The face is very dark, washed out, strongly back-lit, or grey/infrared (night camera) so that features are lost | It is just a bit dim but features are clear |
| 6 | tiny | The face is so small that eyes, nose and mouth cannot be told apart even in the best crop | You can make out the main features in at least one crop |
| 7 | wrong person in tracklet | The 5 crops do not all show the same person (the tracklet switches people), or clearly show someone other than both photos | All crops show one consistent person |
| 8 | gallery mismatch | The check-in photo of the person in the crops is a poor match **because of the photo or a change of appearance**: the photo is very different in pose or light, or the person changed between photo and video (hair, beard, glasses on/off, hat, very different clothing at the neck) | The photos are fine and the person looks the same |
| 9 | look alike | Photos A and B show two different people who look similar (similar age, hair, skin tone, glasses, face shape), so confusion between them is understandable | A and B look clearly different |
| 0 | nothing visible | None of the above explains a possible mistake: the faces look reasonably usable and A and B look clearly different | Any other tag applies |

**Hints:**
- **tiny vs blur:** small and soft is tiny; streaks or double edges are blur. Both can apply.
- **profile vs not face:** a side view where you still see a face is profile; the back of the head is not face.
- **look alike** is about A and B. You do not need to know which one is true to judge it.
- **gallery mismatch** is about the photo of the person in the crops. If you cannot tell which photo that is, tick it only if neither photo resembles the crops because of appearance or photo quality.
- If you hesitate, go with your first impression; spend at most about 30 seconds per tracklet.

### Where the labels go
`outputs/video/mevid/audit/labels_<yourname>.csv`, one row per tracklet: `1` under each ticked tag, empty otherwise. It is saved after every Enter.

## 5. The demo check tool (Part F)

### Start it
One person only. Umar, unless the team decides otherwise.
```
envs\video\Scripts\python.exe scripts\video_demo_check.py --label <yourname>
```

### What you see
- **Top row:** up to 5 face crops from one demo track (the MEVA video), then, last, the **check-in photo of the person the system named**.
- **Bottom panel:** the question "Is the person in the video the person in the photo?", the keys, and your current answer if you come back to a track.

### Keys
| Key | Action |
|---|---|
| `s` | same person (saved, next track) |
| `d` | different person (saved, next track) |
| `u` | unsure: the faces are too small, turned or blurred to judge (saved, next track) |
| `b` | back one track |
| `q` | save and quit (resume later with the same command) |

Use **unsure** freely: it is a valid answer and better than a guess. Labels go to `outputs/video/phase9/demo_check/labels_<yourname>.csv`.

## 6. When you are done
1. Tell Claude on the lab PC (or Umar) that you finished, with your name. Claude then runs:
   - `scripts\mevid_audit.py --agreement labels_<name1>.csv labels_<name2>.csv`: Cohen's kappa per tag and the taxonomy;
   - `scripts\video_demo_check.py --summary labels_<name>.csv`.
2. Only after **both** audit labellers have finished, the key file `key.csv` is committed (its line is removed from `.gitignore`), and the labels are compared with the system's outcomes.
3. The label CSV files are committed with the final Phase 9 commit. Umar runs the git commands.

## 7. Troubleshooting
| Problem | Fix |
|---|---|
| Keys do nothing | Click on the image window first (it needs focus); make sure Caps Lock is off |
| The window is too big for the screen | Use a larger monitor, or tell Claude to lower the zoom factor (`fx=2` in the script) |
| You pressed a wrong key and moved on | Press `b`, fix the ticks, press Enter |
| `FileNotFoundError` for a montage | The montage images are made once on the lab PC. Tell Claude: `scripts\mevid_audit.py --montages` or `scripts\video_demo_check.py --sheet` recreates them (same seeded sample) |
| You want to start over | Ask Claude or Umar to delete your own `labels_<yourname>.csv`; never delete someone else's |
