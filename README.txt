mocap_lab - fix short shins in old Batch E BVH files (option 3)
====================================================================

Old Batch E takes had wrong knee markers: short shins, low knees, floating feet.
These scripts give the legs the actor's correct lengths and put the feet back on
the floor / box tops. Originals are NEVER changed - new files are written.

USE THE v2 SCRIPTS. (leg_fix.py / qc_motion.py = old v1, kept only for reference:
v1 sank toes into boxes.)

Files
-----
  leg_fix_v2.py     fixes the legs, writes NEW files
  qc_motion_v2.py   checks the fixed files (PASS / WARN / FAIL per take)
  bvh_lib.py        shared code (don't run it)
  actor_sizes.csv   correct thigh/shin per actor, from the retests. One line per actor.
                    Only actors listed here get fixed (now: Actor 4, Actor 11).
  requirements.txt  numpy

Setup (once)
------------
  python -m venv venv
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
  .\venv\Scripts\Activate.ps1
  pip install -r requirements.txt

Each new terminal: run the Set-ExecutionPolicy and Activate lines again.

1. Fix 20 takes of one action (example: Actor 4, Low bar)
---------------------------------------------------------
  $b = "G:\My Drive\FieldAI datasets\28-11-2026\1st Half\Bars in the middle\Low bar (knee height)"
  $out = "C:\Users\Telus\Downloads\mocap_lab\output\gaps_A04"
  $files = Get-ChildItem -LiteralPath "$b\Actor 4" -Filter *.bvh | Sort-Object Name | Select-Object -First 20 | ForEach-Object FullName
  python leg_fix_v2.py @files --out $out

  Remove "| Select-Object -First 20" to do every take.

2. QC
-----
  Full check (compares to the originals, incl. box checks):
    python qc_motion_v2.py "$out" --out "$out\qc_ALL.csv"
    (finds each original through the leg_fix_v2_log*.csv files - don't move/rename them)

  Files only, no originals (e.g. a folder on G: like Review):
    python qc_motion_v2.py "G:\My Drive\Review" --out "C:\Users\Telus\Downloads\mocap_lab\output\qc_review.csv"
    (skips box and "same as original" checks)

3. LOOK at a few in Blender (File > Import > Motion Capture (.bvh)).
   Numbers are not enough - always check FAILs and a few random PASSes.

Output (sorted automatically: action > actor)
---------------------------------------------
  output\gaps_A04\
     <Action name>\Actor_04\<take>_legfix_v2.bvh
     leg_fix_v2_log*.csv     what was changed per file
     qc_*.csv                PASS / WARN / FAIL per take, with reason + problem frames
  Add --flat to leg_fix_v2.py to put everything in one folder instead.

What leg_fix_v2 changes
-----------------------
  - thigh and shin set to the actor's correct lengths (same in every frame)
  - feet lowered by how much the old take floated - but never below the surface
    under the foot (floor or box top, found automatically)
  - takes where the actor only stands on boxes (jumps) are detected
  - hips/knees re-bent (2-bone IK) so each ankle follows the original path
  - upper body, arms, head: identical to the original
  - output files keep 1801 frames @ 120 fps (15 s), same as the originals

QC checks (qc_motion_v2.py)
---------------------------
  legs       shin/thigh ratio, knee height
  floor      feet on the floor (not floating / sinking)
  jitter     shaky legs (compared to original if available)
  pops       sudden knee/ankle jumps
  knees      knee bending backwards
  sliding    feet sliding while planted
  upper      upper body unchanged (needs originals)
  box        foot under a box top / toe pushed into a surface (needs originals)

Known limits
------------
  - "Across gap to lower landing": small foot dips (~1-1.5 cm) during landing, a few frames.
  - "knee bends backwards 1-3%" WARNs are already in the originals.
  - Actor_04_*.fbx in Step over are empty (1 s, no skeleton) - same on G:, from the
    original Motive export. Actor motion is only in the BVH files.
  - Actors 1, 2, 6, 10, 12: need a short retest to get their sizes first.

Rules
-----
  - G: drive is READ-ONLY. Write output only under mocap_lab\output.
  - Never overwrite: scripts add _2, _3 ... if a file already exists.
