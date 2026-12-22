```

==============================================================================
1. DATASET HEALTH | files: 5453 | people: 31 | signs: 20
==============================================================================
Hard-QC failures: 12 | soft-flagged: 264 | unreadable/bad-shape: 0
Provenance: logged(v2)=4499, legacy=954
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
     person  files ids  legacy_frac  hard_rate  jump_rate
     Yogesh    201 S12          0.0      0.050      0.373
      Pujan    206 S07          0.0      0.005      0.340
      Biraj    202 S09          0.0      0.000      0.302
      Nigah    201 S05          0.0      0.000      0.169
    Darshan    101 S26          0.0      0.000      0.000
  Bishwojit     47 S30          0.0      0.000      0.000
       Alin    199 S11          0.0      0.000      0.000
   DipeshV2    200 S25          0.0      0.000      0.000
     Jenish    100 S24          0.0      0.000      0.000
    Krishna    200 S15          0.0      0.000      0.000
    Mashiha    200 S10          0.0      0.005      0.000
      Niroj    205 S04          0.0      0.000      0.000
    NirojV2    101 S31          0.0      0.000      0.000
     Dipesh    213 S06          0.0      0.000      0.000
    AyushV2    200 S22          0.0      0.000      0.000
     Pratik    200 S03          0.0      0.000      0.000
    Nishant    200 S13          0.0      0.000      0.000
    PujanV2    201 S28          0.0      0.000      0.000
    Preejan    100 S32          0.0      0.000      0.000
  Sudarshan    201 S02          0.0      0.000      0.000
SudarshanV2    200 S21          0.0      0.000      0.000
   Surendra    100 S23          0.0      0.000      0.000
      Riman    200 S14          0.0      0.000      0.000
   Swastika    200 S08          0.0      0.000      0.000
     aayush    221 S01          0.0      0.000      0.000
    abishek    200 S18          1.0      0.000      0.000
      ashim    152 S20          1.0      0.000      0.000
     pratap    100 S27          0.0      0.000      0.000
       rupa    200 S16          1.0      0.000      0.000
   samridhi    201 S19          1.0      0.000      0.000
     subham    201 S17          1.0      0.000      0.000

QC by provenance (legacy files vs collector-v2 files):
provenance  files  hard  jump_gt3
    legacy    954 0.000     0.000
logged(v2)   4499 0.003     0.053

Cells that differ from the typical 10 files: Alin/ja=9, Biraj/bakulla=12, Biraj/karuwa=9, Biraj/teeto=11, Bishwojit/aap=5, Bishwojit/bakulla=0, Bishwojit/baliyo=2, Bishwojit/ball=5, Bishwojit/buwa=5, Bishwojit/cha=0, Bishwojit/hariyo=5, Bishwojit/idle=0, Bishwojit/ja=0, Bishwojit/janchhu=5, Bishwojit/javelinthrow=0, Bishwojit/jha=0, Bishwojit/ka=0, Bishwojit/karuwa=0, Bishwojit/khanchhu=5, Bishwojit/khusi=0, Bishwojit/ma=5, Bishwojit/pahad=5, Bishwojit/sombar=5, Bishwojit/teeto=0, Darshan/aap=5 ...
[NOTE] signs not recorded by every person (kept; LOPO handles it): {'bakulla': 30, 'cha': 29, 'idle': 29, 'ja': 29, 'javelinthrow': 30, 'jha': 29, 'ka': 29, 'karuwa': 30, 'khusi': 30, 'teeto': 30}

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.986  (min 0.950 for Preejan)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.949         0.949            0.948           0.765           0.051
        RBF-SVM     0.944         0.945            0.942           0.815           0.054
     RandForest     0.925         0.926            0.928           0.697           0.076
Majority(dummy)     0.051         0.007            0.052           0.045           0.011

Pooled random 5-fold (LogReg, leaks the person): acc=0.983

Best model: LogReg
  mean per-person accuracy 0.948  (95% CI over people [0.929, 0.964])
  worst person: rupa = 0.765 | best: AyushV2 = 1.000
  pooled-CV minus LOPO gap: 3.5 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
     rupa    200 0.765    0.733          1.0      0.000        0.0          31.176
    Riman    200 0.855    0.831          0.0      0.000        0.0          26.472
  PujanV2    201 0.861    0.847          0.0      0.000        0.0           9.778
    ashim    152 0.875    0.783          1.0      0.000        0.0          12.913
    Biraj    202 0.881    0.862          0.0      0.302        0.0          57.418
Bishwojit     47 0.915    0.733          0.0      0.000        0.0          36.310
 Surendra    100 0.930    0.925          0.0      0.000        0.0          44.855
     Alin    199 0.945    0.940          0.0      0.000        0.0          32.540
   Pratik    200 0.950    0.949          0.0      0.000        0.0          52.159
   Jenish    100 0.950    0.949          0.0      0.000        0.0          55.519
   pratap    100 0.960    0.960          0.0      0.000        0.0          55.568
  abishek    200 0.960    0.960          1.0      0.000        0.0          42.654

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.55 (p=0.00)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = 0.09 (p=0.62)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.949
  person z-score (ORACLE, not deployable): 0.953
  idle-offset (needs 'idle' for every person): skipped

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
          ma    275           0.889        0.844    0.866          0.977
          ka    274           0.868        0.891    0.879          0.986
        idle    261           0.868        0.931    0.898          0.938
       khusi    271           0.935        0.897    0.915          0.984
    khanchhu    285           0.894        0.944    0.918          0.987
         cha    261           0.895        0.981    0.936          1.000
     bakulla    277           0.966        0.910    0.937          0.980
        buwa    275           0.958        0.924    0.941          0.981
      sombar    275           0.916        0.985    0.949          0.990
       pahad    277           0.967        0.942    0.954          0.994
      baliyo    275           0.992        0.920    0.955          0.987
         aap    287           0.968        0.955    0.961          0.990
          ja    260           0.992        0.946    0.969          0.993
        ball    278           0.982        0.971    0.976          0.987
javelinthrow    270           0.974        0.989    0.982          0.980
     janchhu    275           0.975        0.993    0.984          1.000
       teeto    272           0.982        0.993    0.987          0.990
         jha    261           0.992        0.985    0.988          1.000
      hariyo    275           0.989        0.989    0.989          0.987
      karuwa    269           0.996        0.993    0.994          1.000

Top cross-person confusions (and WHO causes them):
   true     pred  n  pct_of_true                         main_people
     ma       ka 23         0.08      Biraj(6), Riman(6), Nishant(5)
     ka       ma 19         0.07 Krishna(6), Sudarshan(5), Yogesh(2)
  pahad     idle 13         0.05      Biraj(10), Alin(1), Darshan(1)
     ma    khusi 11         0.04   PujanV2(6), Riman(4), Surendra(1)
     ja      cha 10         0.04                            rupa(10)
  khusi khanchhu  9         0.03                             rupa(9)
   buwa khanchhu  9         0.03                Riman(8), abishek(1)
   buwa   sombar  7         0.03                          PujanV2(7)
 baliyo   sombar  7         0.03                          PujanV2(7)
bakulla   sombar  6         0.02                             Alin(6)
bakulla     idle  6         0.02                   rupa(5), ashim(1)
  khusi       ka  6         0.02                  Riman(5), Niroj(1)
     ka khanchhu  6         0.02      rupa(4), Pratik(1), PujanV2(1)
 baliyo      aap  5         0.02              Pratik(4), Surendra(1)
     ma     idle  5         0.02     Pratik(2), Nigah(1), NirojV2(1)

Person x sign cells with recall < 0.7: 29
         Biraj / pahad          recall 0.00
         Riman / ma             recall 0.00
          rupa / ja             recall 0.00
       PujanV2 / baliyo         recall 0.10
         Riman / buwa           recall 0.10
          rupa / ka             recall 0.10
          rupa / khusi          recall 0.10
         Biraj / ma             recall 0.20
       PujanV2 / buwa           recall 0.30
         ashim / khusi          recall 0.30
          rupa / bakulla        recall 0.30
          Alin / bakulla        recall 0.40
       Krishna / ka             recall 0.40
       PujanV2 / ma             recall 0.40
         Riman / khusi          recall 0.40

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
 person  finger_agreement  wrist_agreement
PujanV2             0.410            0.960
  ashim             0.413            0.916
  Riman             0.414            0.964
Krishna             0.435            0.953
Preejan             0.470            0.956
 Yogesh             0.608            0.962
   rupa             0.618            0.936
abishek             0.627            0.953

Signs that people perform most differently from each other (finger waveform):
    sign  finger_agreement  wrist_agreement
 janchhu             0.338            0.971
  hariyo             0.468            0.962
    ball             0.511            0.902
   pahad             0.524            0.948
   teeto             0.656            0.930
   khusi             0.662            0.961
khanchhu             0.667            0.944
    idle             0.694            0.958

Feature-space outlier people (distance of the person's average sign profile from the group median):
 person  distance     z
  ashim     6.971 1.968
Preejan     6.495 1.651
Darshan     6.287 1.512
Krishna     5.989 1.314
PujanV2     5.689 1.115
AyushV2     5.636 1.079

Person-ID accuracy from features: 0.75 (chance 0.03). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.570  2p:0.787  3p:0.813  4p:0.821  5p:0.867  6p:0.843  8p:0.910  10p:0.914  12p:0.894  16p:0.931  20p:0.941  24p:0.947  28p:0.952  30p:0.952
  gain over the last two steps (24 -> 30 people): +0.43 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 30p:0.952  40p:0.959  60p:0.968  100p:0.976

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.933  2rep:0.948  3rep:0.950  4rep:0.948  5rep:0.948  6rep:0.953  8rep:0.951  10rep:0.951
  -> within 0.5 pp of the best value from 2 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 94.8% mean per-person accuracy (95% CI 92.9% to 96.4%), worst person 76.5%, chance 5.0%.
   -> some people are clearly harder (rupa, Riman, PujanV2). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 3 people have >30% of files with more than 3 glitch frames (Biraj, Pujan, Yogesh). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
   Legacy files: 954. Mixed old/new collection is a confound (person x firmware x calibration). Record every NEW person with collector v2 only.
3. WEAK SIGNS (LOPO F1 < 0.90): ma, ka, idle. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 1.8 pp, person std 5.1 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +0.43 pp. Flattening: returns are diminishing.
5. REPETITIONS: ~2 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.949 | oracle 0.953. The oracle is an upper bound, not a deployable result.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
