```

==============================================================================
1. DATASET HEALTH | files: 4605 | people: 25 | signs: 20
==============================================================================
Reserved (frozen test) people, NOT used in this analysis: ['AyushV2', 'DipeshV2', 'SudarshanV2'] (600 files)
Hard-QC failures: 12 | soft-flagged: 255 | unreadable/bad-shape: 0
Provenance: logged(v2)=3651, legacy=954
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
   person  files ids  legacy_frac  hard_rate  jump_rate
   Yogesh    201 S12          0.0      0.050      0.373
    Pujan    206 S07          0.0      0.005      0.340
    Biraj    202 S09          0.0      0.000      0.302
    Nigah    201 S05          0.0      0.000      0.169
     Alin    199 S11          0.0      0.000      0.000
   Jenish    100 S24          0.0      0.000      0.000
  Krishna    200 S15          0.0      0.000      0.000
   Dipesh    213 S06          0.0      0.000      0.000
  Darshan    101 S26          0.0      0.000      0.000
    Niroj    205 S04          0.0      0.000      0.000
  Mashiha    200 S10          0.0      0.005      0.000
   Pratik    200 S03          0.0      0.000      0.000
  Nishant    200 S13          0.0      0.000      0.000
    Riman    200 S14          0.0      0.000      0.000
Sudarshan    201 S02          0.0      0.000      0.000
 Surendra    100 S23          0.0      0.000      0.000
  PujanV2    201 S28          0.0      0.000      0.000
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
logged(v2)   3651 0.003     0.066

Cells that differ from the typical 10 files: Alin/ja=9, Biraj/bakulla=12, Biraj/karuwa=9, Biraj/teeto=11, Darshan/aap=5, Darshan/bakulla=5, Darshan/baliyo=5, Darshan/ball=5, Darshan/buwa=5, Darshan/cha=5, Darshan/hariyo=5, Darshan/idle=5, Darshan/ja=5, Darshan/janchhu=5, Darshan/javelinthrow=5, Darshan/jha=5, Darshan/ka=5, Darshan/karuwa=5, Darshan/khanchhu=5, Darshan/khusi=5, Darshan/ma=5, Darshan/pahad=6, Darshan/sombar=5, Darshan/teeto=5, Dipesh/bakulla=13 ...
[NOTE] signs not recorded by every person (kept; LOPO handles it): {'cha': 24, 'idle': 24, 'ja': 24, 'jha': 24, 'ka': 24}

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.988  (min 0.965 for samridhi)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.939         0.939            0.939           0.745           0.062
        RBF-SVM     0.934         0.934            0.934           0.805           0.053
Majority(dummy)     0.048         0.007            0.048           0.000           0.010

Pooled random 5-fold (LogReg, leaks the person): acc=0.985

Best model: LogReg
  mean per-person accuracy 0.939  (95% CI over people [0.912, 0.960])
  worst person: rupa = 0.745 | best: Mashiha = 1.000
  pooled-CV minus LOPO gap: 4.7 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
     rupa    200 0.745    0.707          1.0      0.000        0.0          31.176
    Riman    200 0.830    0.805          0.0      0.000        0.0          26.472
    ashim    152 0.836    0.705          1.0      0.000        0.0          12.913
  PujanV2    201 0.861    0.846          0.0      0.000        0.0           9.778
    Biraj    202 0.876    0.857          0.0      0.302        0.0          57.418
   Jenish    100 0.930    0.919          0.0      0.000        0.0          55.519
   Pratik    200 0.930    0.925          0.0      0.000        0.0          52.159
     Alin    199 0.945    0.940          0.0      0.000        0.0          32.540
 Surendra    100 0.950    0.948          0.0      0.000        0.0          44.855
 Swastika    200 0.960    0.960          0.0      0.000        0.0          69.982
Sudarshan    201 0.960    0.958          0.0      0.000        0.0          55.478
    Nigah    201 0.960    0.960          0.0      0.169        0.0          65.764

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.40 (p=0.05)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = 0.02 (p=0.92)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.939
  person z-score (ORACLE, not deployable): 0.948
  idle-offset (needs 'idle' for every person): skipped

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
          ma    230           0.872        0.826    0.848          0.972
          ka    234           0.835        0.868    0.851          0.983
       khusi    231           0.935        0.866    0.899          0.989
    khanchhu    240           0.871        0.929    0.899          0.984
        idle    221           0.880        0.928    0.903          0.946
         cha    221           0.867        0.977    0.919          1.000
     bakulla    236           0.972        0.873    0.920          0.984
        buwa    230           0.942        0.922    0.932          0.984
       pahad    232           0.943        0.931    0.937          0.992
      baliyo    233           0.991        0.897    0.941          0.992
      sombar    230           0.901        0.987    0.942          0.996
         aap    242           0.946        0.946    0.946          1.000
          ja    220           0.995        0.936    0.965          0.991
        ball    233           0.974        0.974    0.974          0.984
javelinthrow    230           0.974        0.983    0.978          0.980
      hariyo    230           0.974        0.987    0.981          0.992
     janchhu    230           0.970        0.991    0.981          1.000
         jha    221           0.986        0.977    0.982          1.000
       teeto    232           0.983        0.991    0.987          0.988
      karuwa    229           0.996        0.991    0.993          1.000

Top cross-person confusions (and WHO causes them):
   true     pred  n  pct_of_true                         main_people
     ma       ka 23         0.10      Biraj(6), Riman(6), Nishant(5)
     ka       ma 20         0.09 Krishna(6), Sudarshan(5), Dipesh(2)
  pahad     idle 12         0.05      Biraj(10), Alin(1), Darshan(1)
   buwa khanchhu 12         0.05                Riman(8), PujanV2(4)
  khusi       ka 11         0.05        Riman(8), ashim(2), Niroj(1)
  khusi khanchhu 10         0.04                            rupa(10)
bakulla   sombar 10         0.04                   Alin(6), ashim(4)
     ka      cha 10         0.04                            rupa(10)
     ja      cha 10         0.05                            rupa(10)
     ma    khusi  9         0.04                PujanV2(6), Riman(3)
bakulla      cha  7         0.03                             rupa(7)
 baliyo      aap  7         0.03                           Pratik(7)
 baliyo   sombar  6         0.03             PujanV2(5), Swastika(1)
   ball    pahad  5         0.02                   rupa(4), ashim(1)
     ma     idle  5         0.02     Pratik(2), Nigah(1), PujanV2(1)

Person x sign cells with recall < 0.7: 29
         Biraj / pahad          recall 0.00
          rupa / ja             recall 0.00
          rupa / ka             recall 0.00
          rupa / khusi          recall 0.00
         Riman / buwa           recall 0.10
         Riman / khusi          recall 0.10
         Riman / ma             recall 0.10
          rupa / bakulla        recall 0.10
         Biraj / ma             recall 0.20
        Jenish / idle           recall 0.20
       PujanV2 / baliyo         recall 0.20
        Pratik / baliyo         recall 0.30
       PujanV2 / ma             recall 0.30
         ashim / khusi          recall 0.30
          Alin / bakulla        recall 0.40

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
 person  finger_agreement  wrist_agreement
  ashim             0.396            0.921
Krishna             0.414            0.959
PujanV2             0.421            0.956
  Riman             0.428            0.960
   rupa             0.608            0.941
 Yogesh             0.621            0.959
abishek             0.625            0.953
  Nigah             0.680            0.945

Signs that people perform most differently from each other (finger waveform):
    sign  finger_agreement  wrist_agreement
 janchhu             0.282            0.969
  hariyo             0.384            0.963
    ball             0.505            0.918
   pahad             0.515            0.954
khanchhu             0.626            0.946
   khusi             0.640            0.965
   teeto             0.650            0.935
    idle             0.703            0.968

Feature-space outlier people (distance of the person's average sign profile from the group median):
  person  distance     z
   ashim     6.744 1.920
 Darshan     6.616 1.833
  Jenish     5.827 1.298
 Krishna     5.821 1.294
 PujanV2     5.635 1.169
Surendra     5.298 0.940

Person-ID accuracy from features: 0.77 (chance 0.04). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.612  2p:0.827  3p:0.859  4p:0.866  5p:0.871  6p:0.894  8p:0.881  10p:0.913  12p:0.929  16p:0.928  20p:0.934  24p:0.950
  gain over the last two steps (16 -> 24 people): +2.26 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 24p:0.943  40p:0.955  60p:0.963  100p:0.971

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.923  2rep:0.947  3rep:0.941  4rep:0.941  5rep:0.939  6rep:0.939  8rep:0.953  10rep:0.958
  -> within 0.5 pp of the best value from 10 repetition(s) per sign per person onward

==============================================================================
7. FINAL EVALUATION on reserved people (run this ONCE, do not tune on it)
==============================================================================
Model: LogReg trained on 25 dev people, tested on 3 reserved people (600 files)
  accuracy 0.983 | macro-F1 0.983
     person  files  acc  macroF1
    AyushV2    200 1.00    1.000
   DipeshV2    200 0.98    0.980
SudarshanV2    200 0.97    0.968

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 93.9% mean per-person accuracy (95% CI 91.2% to 96.0%), worst person 74.5%, chance 5.0%.
   -> some people are clearly harder (rupa, Riman, ashim). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 3 people have >30% of files with more than 3 glitch frames (Biraj, Pujan, Yogesh). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
   Legacy files: 954. Mixed old/new collection is a confound (person x firmware x calibration). Record every NEW person with collector v2 only.
3. WEAK SIGNS (LOPO F1 < 0.90): ma, ka, khusi, khanchhu. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 2.4 pp, person std 6.2 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +2.26 pp. Still rising: keep adding people.
5. REPETITIONS: ~10 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.939 | oracle 0.948. The oracle is an upper bound, not a deployable result.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
