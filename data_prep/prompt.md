# SAM 3 prompt specification — source of truth

This file is **read by `data_prep/sam3_autolabel.py` at runtime**. The marked YAML block below
is parsed and used to decide what SAM 3 segments and what it rejects.

Precedence for every setting:

```text
CLI argument  >  prompt.md spec  >  config/prompts.yaml fallback
```

So editing this file changes the next run without touching Python code.

---

<!-- SAM3_SPEC_START -->
```yaml
class_id: 0
class_name: bag

# Short noun phrases sent to SAM 3. Vision features are computed once and reused,
# so extra prompts are cheaper than a fresh full inference each time.
positive_prompts:
  - bag
  - white sack
  - sack being carried

# Hard negatives: SAM 3 is also run with these phrases. A positive mask is dropped
# if it overlaps any negative mask by more than hard_negative_iou.
# NOTE: "person" is deliberately NOT here — carried bags overlap the carrier.
negative_prompts:
  - pile of sacks
  - stack of white sacks
  - cardboard box
  - trolley
  - truck tailgate
  - yellow tarp
  - CCTV timestamp overlay

hard_negative_iou: 0.30

# Filters applied after segmentation.
threshold: 0.50
mask_threshold: 0.50
min_area_frac: 0.0005
max_area_frac: 0.25
nms_iou: 0.65
```
<!-- SAM3_SPEC_END -->

---

## 1. One-sentence rule

Segment **each individual bag or white sack that a person is currently carrying, lifting,
handing over, or placing into the truck**. One mask per physical bag. Do **not** segment
stacks/piles, people, or the truck/dock scene.

This matches `src/bagcount/counter.py`: a count happens when a tracked bag crosses the
truck/dock boundary. Static bags in a pile must never become detections.

---

## 2. Positive class (`0: bag`) — include ONLY these

A valid instance is:

- a cloth or plastic **bag / sack / gunny bag** with a visible, closed silhouette;
- being **held, carried on the hand/shoulder/head, lifted from a pile, passed to another
  worker, or put into the truck**;
- large enough to be a real bag, small enough to be one bag (not a pile);
- inside the truck bed, dock/tarp area, or transit band between them.

Good examples:

- worker gripping a white sack by the top and swinging it toward the truck;
- sack resting on a worker's shoulder while he walks;
- sack halfway over the tailgate during loading;
- two workers holding opposite ends of the same sack → **one** mask, not two.

---

## 3. Hard negatives — what gets eliminated

The YAML block above runs SAM 3 with `negative_prompts` on every frame. Any positive mask
whose **mask IoU** with a negative mask exceeds `hard_negative_iou` is discarded and recorded
in `labels_meta.json` as `rejected_by_negative`.

| Negative phrase | Removes |
|---|---|
| `pile of sacks` | stacks and piles of resting bags |
| `stack of white sacks` | the same pile from another wording |
| `cardboard box` | boxes mistaken for sacks |
| `trolley` | trolleys/carts |
| `truck tailgate` | truck structures |
| `yellow tarp` | dock tarp / background fabric |
| `CCTV timestamp overlay` | burned-in text and overlays |

Additional rules:

- `min_area_frac` drops tiny specks.
- `max_area_frac` drops giant pile/background masks.
- `nms_iou` removes duplicate masks of the same bag.
- **Do not add `person` to `negative_prompts` by default.** A carried bag overlaps the
  person holding it, so a person-negative would delete true positives. If you must, set
  `hard_negative_iou` very low and review `previews/` carefully.

---

## 4. Other things to exclude manually during review

Even with the negative pass, reject these in LabelMe:

- bags lying still on the truck bed or dock;
- people, hands, arms, clothing, hats, gloves;
- shadows, reflections, count line, arrows, logos;
- empty loose plastic sheeting with no bag shape;
- ambiguous tiny/occluded blobs.

When in doubt, **leave the frame unlabeled**.

---

## 5. How the script uses this file

```text
run_sam3_cpu.sh
  → run_sam3_local.sh
    → sam3_autolabel.py
      → reads data_prep/prompt.md      ← positive/negative prompts + filters
        → reads config/prompts.yaml   ← model id, device, image size, fps, split
          → SAM 3
```

Relevant CLI options:

```bash
--prompt-file data_prep/prompt.md          # default; change to another spec file
--prompt "bag" --prompt "white sack"      # override positive_prompts
--no-hard-negatives                       # skip negative pass (faster)
--hard-negative-iou 0.4                   # override overlap rejection
--confidence / --mask-threshold / --min-area / --max-area / --iou
```

CPU speed switches:

```bash
# fastest: one positive prompt, no negative pass
SAM3_PROMPT="bag" SAM3_NO_HARD_NEGATIVES=1 ./data_prep/run_sam3_cpu.sh ...

# default: full prompt.md spec (slower, more precise)
./data_prep/run_sam3_cpu.sh ...
```

`config/prompts.yaml` still controls the model (`unsloth/sam3.1`), device, resolution, batch
size, video FPS and train/val split. Its prompt/filter keys are only fallbacks when this file
is missing or a key is absent.

---

## 6. Copy/paste instruction for a reviewer

```text
Target class: 0 = bag.
Segment one polygon per individual bag or white sack that a person is actively carrying,
lifting, handing over, or loading into the truck.
Keep only the bag silhouette, not the person holding it.
Exclude piled/stacked/resting sacks, people, clothing, trolleys, boxes, truck/dock structures,
tarp, shadows, overlays, and any white object that is not a bag.
If a bag is ambiguous or only a tiny fragment is visible, skip it.
```
