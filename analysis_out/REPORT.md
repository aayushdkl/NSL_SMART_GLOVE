```

==============================================================================
1. DATASET HEALTH | files: 5956 | people: 36 | signs: 20
==============================================================================
Hard-QC failures: 12 | soft-flagged: 274 | unreadable/bad-shape: 0
Provenance: logged(v2)=5002, legacy=954
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
     person  files ids  legacy_frac  hard_rate  jump_rate
     Yogesh    201 S12          0.0      0.050      0.373
      Pujan    206 S07          0.0      0.005      0.340
      Biraj    202 S09          0.0      0.000      0.302
      Nigah    201 S05          0.0      0.000      0.169
  Bishwojit     47 S30          0.0      0.000      0.000
    AyushV2    200 S22          0.0      0.000      0.000
       Alin    199 S11          0.0      0.000      0.000
    Darshan    101 S26          0.0      0.000      0.000
     Jenish    100 S24          0.0      0.000      0.000
    Krishna    200 S15          0.0      0.000      0.000
     Dipesh    213 S06          0.0      0.000      0.000
     Deepak    101 S36          0.0      0.000      0.000
     Neelam    100 S35          0.0      0.000      0.000
    Mashiha    200 S10          0.0      0.005      0.000
    NirojV2    101 S31          0.0      0.000      0.000
      Niroj    205 S04          0.0      0.000      0.000
    Nishant    200 S13          0.0      0.000      0.000
     Pratik    200 S03          0.0      0.000      0.000
    Preejan    100 S32          0.0      0.000      0.000
   DipeshV2    200 S25          0.0      0.000      0.000
     Prince    101 S37          0.0      0.000      0.000
    PujanV2    201 S28          0.0      0.000      0.000
      Riman    200 S14          0.0      0.000      0.000
      Rahul    101 S34          0.0      0.000      0.000
  Sudarshan    201 S02          0.0      0.000      0.000
SudarshanV2    200 S21          0.0      0.000      0.000
   Surendra    100 S23          0.0      0.000      0.000
     Shreya    100 S33          0.0      0.000      0.000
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
logged(v2)   5002 0.002     0.048

Cells that differ from the typical 10 files: Alin/ja=9, Biraj/bakulla=12, Biraj/karuwa=9, Biraj/teeto=11, Bishwojit/aap=5, Bishwojit/bakulla=0, Bishwojit/baliyo=2, Bishwojit/ball=5, Bishwojit/buwa=5, Bishwojit/cha=0, Bishwojit/hariyo=5, Bishwojit/idle=0, Bishwojit/ja=0, Bishwojit/janchhu=5, Bishwojit/javelinthrow=0, Bishwojit/jha=0, Bishwojit/ka=0, Bishwojit/karuwa=0, Bishwojit/khanchhu=5, Bishwojit/khusi=0, Bishwojit/ma=5, Bishwojit/pahad=5, Bishwojit/sombar=5, Bishwojit/teeto=0, Darshan/aap=5 ...
[NOTE] signs not recorded by every person (kept; LOPO handles it): {'bakulla': 35, 'cha': 34, 'idle': 34, 'ja': 34, 'javelinthrow': 35, 'jha': 34, 'ka': 34, 'karuwa': 35, 'khusi': 35, 'teeto': 35}

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.985  (min 0.950 for Preejan)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.943         0.944            0.938           0.730           0.062
        RBF-SVM     0.944         0.945            0.940           0.810           0.054
     RandForest     0.925         0.926            0.925           0.736           0.073
Majority(dummy)     0.051         0.007            0.052           0.045           0.010

Pooled random 5-fold (LogReg, leaks the person): acc=0.980

Best model: RBF-SVM
  mean per-person accuracy 0.940  (95% CI over people [0.921, 0.957])
  worst person: Neelam = 0.810 | best: AyushV2 = 1.000
  pooled-CV minus LOPO gap: 4.0 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
   Neelam    100 0.810    0.789          0.0      0.000        0.0          31.227
    Riman    200 0.820    0.796          0.0      0.000        0.0          26.472
   Shreya    100 0.820    0.773          0.0      0.000        0.0          27.664
    Biraj    202 0.866    0.845          0.0      0.302        0.0          57.418
  PujanV2    201 0.871    0.861          0.0      0.000        0.0           9.778
Bishwojit     47 0.872    0.751          0.0      0.000        0.0          36.310
   Deepak    101 0.881    0.873          0.0      0.000        0.0          22.232
     rupa    200 0.895    0.868          1.0      0.000        0.0          31.176
  Preejan    100 0.910    0.905          0.0      0.000        0.0          21.948
    ashim    152 0.921    0.868          1.0      0.000        0.0          12.913
    Nigah    201 0.925    0.930          0.0      0.169        0.0          65.764
     Alin    199 0.930    0.920          0.0      0.000        0.0          32.540

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.58 (p=0.00)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = 0.03 (p=0.87)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.944
  person z-score (ORACLE, not deployable): 0.956
  idle-offset (needs 'idle' for every person): skipped

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
          ka    299           0.891        0.823    0.856          0.988
    khanchhu    310           0.812        0.945    0.873          0.989
          ma    300           0.886        0.877    0.881          0.975
        idle    286           0.831        0.948    0.886          0.930
      baliyo    300           0.960        0.890    0.924          0.984
      sombar    300           0.906        0.960    0.932          0.992
       khusi    296           0.974        0.899    0.935          0.986
     bakulla    302           0.989        0.897    0.941          0.983
       pahad    304           0.959        0.934    0.947          0.990
         aap    312           0.943        0.952    0.947          0.992
        buwa    300           0.976        0.933    0.954          0.983
         cha    286           0.949        0.969    0.958          1.000
     janchhu    300           0.952        0.983    0.967          1.000
        ball    304           0.977        0.970    0.974          0.972
       teeto    297           0.967        0.987    0.977          0.986
javelinthrow    295           0.986        0.973    0.980          0.983
          ja    285           0.993        0.972    0.982          0.994
      hariyo    300           0.990        0.987    0.988          0.978
         jha    286           0.993        0.997    0.995          1.000
      karuwa    294           1.000        0.993    0.997          1.000

Top cross-person confusions (and WHO causes them):
   true     pred  n  pct_of_true                         main_people
     ka       ma 25         0.08 Krishna(10), samridhi(8), Dipesh(4)
     ma       ka 22         0.07     Biraj(7), Deepak(3), Preejan(3)
  khusi khanchhu 16         0.05                   rupa(9), Riman(7)
     ka khanchhu 15         0.05      Neelam(5), Preejan(4), rupa(4)
 baliyo khanchhu 14         0.05    abishek(5), Neelam(4), Shreya(3)
   buwa khanchhu 10         0.03       Riman(8), Neelam(1), ashim(1)
bakulla   sombar  9         0.03                   Alin(8), ashim(1)
     ka      cha  9         0.03                 rupa(6), PujanV2(3)
     ja     idle  8         0.03      Alin(4), Deepak(1), Nishant(1)
 baliyo   sombar  7         0.02                          PujanV2(7)
    cha     idle  6         0.02      Nigah(3), Pratik(2), Yogesh(1)
  khusi       ma  6         0.02                         Swastika(6)
     ma khanchhu  6         0.02                  Riman(4), Biraj(2)
 sombar  janchhu  6         0.02                Shreya(5), Deepak(1)
  pahad  janchhu  6         0.02                            Biraj(6)

Person x sign cells with recall < 0.7: 34
       Krishna / ka             recall 0.00
        Neelam / bakulla        recall 0.00
        Neelam / ka             recall 0.00
         Riman / ma             recall 0.00
        Shreya / aap            recall 0.00
        Shreya / baliyo         recall 0.00
        Shreya / sombar         recall 0.00
          rupa / ka             recall 0.00
         Biraj / ma             recall 0.10
       PujanV2 / baliyo         recall 0.10
         Riman / buwa           recall 0.10
          rupa / khusi          recall 0.10
          Alin / bakulla        recall 0.20
         Biraj / pahad          recall 0.20
        Neelam / baliyo         recall 0.20

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
 person  finger_agreement  wrist_agreement
PujanV2             0.411            0.962
  ashim             0.415            0.917
  Riman             0.417            0.962
Krishna             0.438            0.950
Preejan             0.468            0.957
 Shreya             0.500            0.908
 Neelam             0.550            0.905
 Yogesh             0.609            0.960

Signs that people perform most differently from each other (finger waveform):
    sign  finger_agreement  wrist_agreement
 janchhu             0.345            0.972
  hariyo             0.451            0.961
    ball             0.514            0.898
   pahad             0.540            0.949
   teeto             0.653            0.925
   khusi             0.665            0.959
khanchhu             0.667            0.941
  sombar             0.686            0.973

Feature-space outlier people (distance of the person's average sign profile from the group median):
 person  distance     z
  ashim     6.999 1.949
Preejan     6.503 1.611
Darshan     6.347 1.505
 Shreya     6.139 1.363
Krishna     5.985 1.258
AyushV2     5.632 1.017

Person-ID accuracy from features: 0.74 (chance 0.03). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.612  2p:0.807  3p:0.861  4p:0.910  5p:0.915  6p:0.925  8p:0.926  10p:0.931  12p:0.938  16p:0.941  20p:0.959  24p:0.952  28p:0.954  32p:0.957  35p:0.955
  gain over the last two steps (28 -> 35 people): +0.11 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 35p:0.961  40p:0.964  60p:0.970  100p:0.976

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.945  2rep:0.957  3rep:0.958  4rep:0.959  5rep:0.957  6rep:0.958  8rep:0.955  10rep:0.957
  -> within 0.5 pp of the best value from 2 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 94.0% mean per-person accuracy (95% CI 92.1% to 95.7%), worst person 81.0%, chance 5.0%.
   -> some people are clearly harder (Neelam, Riman, Shreya). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 3 people have >30% of files with more than 3 glitch frames (Biraj, Pujan, Yogesh). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
   Legacy files: 954. Mixed old/new collection is a confound (person x firmware x calibration). Record every NEW person with collector v2 only.
3. WEAK SIGNS (LOPO F1 < 0.90): ka, khanchhu, ma, idle. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 1.8 pp, person std 5.4 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +0.11 pp. Flattening: returns are diminishing.
5. REPETITIONS: ~2 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.944 | oracle 0.956. The oracle is an upper bound, not a deployable result.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
