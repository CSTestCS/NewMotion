# NewMotion

A Windows application that turns video footage of a character into a Mixamo-compatible animation.

Everything runs on your own computer. Neural networks (about 1 GB) are downloaded the first time they are needed.
A DirectX 12 graphics card is used when there is one; without it everything still works, but much more slowly.
On first use NewMotion times the graphics card against the processor and keeps the faster one, since weak integrated
graphics can lose. Set the environment variable `NEWMOTION_CPU=1` or `NEWMOTION_GPU=1` to decide yourself.

## Install

Each push builds the application: open the latest run under **Actions → Build Windows app** and download

* `NewMotion-Setup`, the installer, or
* `NewMotion-portable`, a folder to unzip and run `NewMotion.exe` from.

The executable is not code-signed, so Windows SmartScreen may ask you to confirm the first start.

## Use

1. **Footage.** Add a video. It is searched for cuts and characters. Colours, build, face and general appearance are
   recorded for every sighting, so a character is recognised again in other shots and when only partly visible.
2. **Characters.** Confirm, reject, rename or merge the characters found. If one of them shows two people, press
   *Two people in one?*: all appearances are shown as pictures, those that look like someone else are marked already,
   and a click corrects them. Clicking a box in the video corrects a single appearance, and *Add missed character* lets
   you draw a box around somebody who was not found. Save the project whenever you like, then choose the character to
   convert.
3. **Skeleton.** Three stills showing the whole body are chosen and the skeleton is placed on them. It has every bone of
   a Mixamo rig. The front of each bone is blue and has a fin; its back is orange. Three markers are spread evenly
   along every bone. Drag joints to move them, drag a fin to roll a bone, and use the side view to correct depth.
   *Compare stills* finds the one set of proportions that explains all three; *Confirm skeleton* makes them law.
4. **Camera and motion.** The background of every shot is tracked to recover the camera and a 3D scan of each location;
   shots filmed in the same place are joined. The character is then followed through that space with the camera, the
   scan and the locked proportions as fixed facts.
5. **Preview and export.** Import an FBX model rigged by Mixamo, watch it from any angle or through the film camera, and
   export the animation as FBX with or without the model.

## What to expect

* **Absolute size cannot be seen in footage.** Set the character's height in step 3 if you know it.
* Limbs that no camera sees are filled in plausibly from the rest of the body, not measured.
* Depth is less certain than position in the picture, above all for limbs pointing straight at the camera.
* The zoom is assumed constant within a shot. Shots without any visible background texture are treated as locked off.
* On a rendered test clip with known motion (two mannequins, three shots, moving cameras), joints in view were on average
  5 to 11 cm from the truth relative to the hips, and the camera's direction was within 0.4 degrees. Most of the joint
  error is depth; the error seen from the camera is a small fraction of it.
* Finger motion is only recovered in close shots.

## Develop

```
pip install -e .[dev]
python -m newmotion                 # run
python -m pytest                    # test
pyinstaller packaging/newmotion.spec
python -m newmotion --self-test OUT [VIDEO [MODEL.fbx]]   # the whole workflow, unattended
```

`newmotion/core` holds the FBX reader and writer, the skeleton, the solver and the networks, `newmotion/pipeline` the
four processing stages, and `newmotion/ui` the interface. See `THIRD_PARTY.md` for the components used.

If something goes wrong, the details are in `%LOCALAPPDATA%\NewMotion\newmotion.log`.
