```

==============================================================================
1. DATASET HEALTH | files: 4003 | people: 20 | signs: 20
==============================================================================
Hard-QC failures: 12 | soft-flagged: 250 | unreadable/bad-shape: 0
Provenance: logged(v2)=3049, legacy=954
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
   person  files ids  legacy_frac  hard_rate  jump_rate
   Yogesh    201 S12          0.0      0.050      0.373
    Pujan    206 S07          0.0      0.005      0.340
    Biraj    202 S09          0.0      0.000      0.302
    Nigah    201 S05          0.0      0.000      0.169
  Krishna    200 S15          0.0      0.000      0.000
   Dipesh    213 S06          0.0      0.000      0.000
     Alin    199 S11          0.0      0.000      0.000
    Niroj    205 S04          0.0      0.000      0.000
  Nishant    200 S13          0.0      0.000      0.000
   Pratik    200 S03          0.0      0.000      0.000
    Riman    200 S14          0.0      0.000      0.000
  Mashiha    200 S10          0.0      0.005      0.000
Sudarshan    201 S02          0.0      0.000      0.000
 Swastika    200 S08          0.0      0.000      0.000
   aayush    221 S01          0.0      0.000      0.000
  abishek    200 S18          1.0      0.000      0.000
    ashim    152 S20          1.0      0.000      0.000
     rupa    200 S16          1.0      0.000      0.000
 samridhi    201 S19          1.0      0.000      0.000
   subham    201 S17          1.0      0.000      0.000

QC by provenance (legacy files vs collector-v2 files):
provenance  files  hard  jump_gt3
    legacy    954 0.000     0.000
logged(v2)   3049 0.004     0.079

Cells that differ from the typical 10 files: Alin/ja=9, Biraj/bakulla=12, Biraj/karuwa=9, Biraj/teeto=11, Dipesh/bakulla=13, Dipesh/ka=20, Nigah/jha=11, Niroj/baliyo=11, Niroj/ka=14, Pujan/aap=11, Pujan/baliyo=11, Pujan/ball=13, Pujan/cha=11, Sudarshan/idle=11, Yogesh/baliyo=11, Yogesh/sombar=9, Yogesh/teeto=11, aayush/aap=20, aayush/ja=11, aayush/khanchhu=20, ashim/bakulla=11, ashim/cha=0, ashim/idle=0, ashim/ja=0, ashim/jha=0 ...
[NOTE] signs not recorded by every person (kept; LOPO handles it): {'cha': 19, 'idle': 19, 'ja': 19, 'jha': 19, 'ka': 19}

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.988  (min 0.965 for samridhi)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.938         0.938            0.936            0.74           0.066
        RBF-SVM     0.932         0.933            0.931            0.79           0.056
     RandForest     0.919         0.920            0.918            0.76           0.071
Majority(dummy)     0.048         0.007            0.047            0.00           0.011

Pooled random 5-fold (LogReg, leaks the person): acc=0.984

Best model: LogReg
  mean per-person accuracy 0.936  (95% CI over people [0.905, 0.961])
  worst person: rupa = 0.740 | best: Mashiha = 1.000
  pooled-CV minus LOPO gap: 4.8 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
     rupa    200 0.740    0.700          1.0      0.000        0.0          31.176
    ashim    152 0.809    0.695          1.0      0.000        0.0          12.913
    Riman    200 0.865    0.839          0.0      0.000        0.0          26.472
    Biraj    202 0.881    0.871          0.0      0.302        0.0          57.418
     Alin    199 0.920    0.914          0.0      0.000        0.0          32.540
   Pratik    200 0.930    0.922          0.0      0.000        0.0          52.159
    Nigah    201 0.935    0.934          0.0      0.169        0.0          65.764
  abishek    200 0.950    0.950          1.0      0.000        0.0          42.654
  Krishna    200 0.950    0.946          0.0      0.000        0.0          19.510
Sudarshan    201 0.955    0.953          0.0      0.000        0.0          55.478
 Swastika    200 0.960    0.960          0.0      0.000        0.0          69.982
  Nishant    200 0.970    0.969          0.0      0.000        0.0          52.934

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.61 (p=0.00)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = 0.12 (p=0.61)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.938
  person z-score (ORACLE, not deployable): 0.952
  idle-offset (needs 'idle' for every person): skipped

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
          ma    200           0.863        0.850    0.856          0.975
          ka    204           0.859        0.863    0.861          0.989
    khanchhu    210           0.827        0.933    0.877          0.985
        idle    191           0.880        0.921    0.900          0.937
       khusi    201           0.937        0.881    0.908          0.986
     bakulla    206           0.967        0.859    0.910          0.980
       pahad    201           0.917        0.935    0.926          0.990
         cha    191           0.879        0.984    0.928          1.000
         aap    211           0.938        0.929    0.933          1.000
        buwa    200           0.940        0.935    0.937          0.990
      baliyo    203           0.979        0.901    0.938          0.990
          ja    190           0.989        0.926    0.957          0.989
      sombar    200           0.934        0.985    0.959          0.995
        ball    203           0.980        0.956    0.968          0.990
       teeto    202           0.980        0.960    0.970          0.990
javelinthrow    200           0.970        0.985    0.978          0.975
      hariyo    200           0.980        0.985    0.983          1.000
     janchhu    200           0.985        0.995    0.990          1.000
         jha    191           0.995        0.990    0.992          1.000
      karuwa    199           1.000        0.990    0.995          1.000

Top cross-person confusions (and WHO causes them):
   true     pred  n  pct_of_true                         main_people
     ma       ka 17         0.08      Biraj(6), Nishant(5), Riman(3)
     ka       ma 13         0.06 Krishna(6), Sudarshan(5), Dipesh(1)
  khusi khanchhu 10         0.05                            rupa(10)
     ja      cha 10         0.05                            rupa(10)
     ka khanchhu  9         0.04                    rupa(5), Alin(4)
  pahad     idle  9         0.04                   Biraj(8), Alin(1)
 baliyo      aap  8         0.04                           Pratik(8)
   buwa khanchhu  8         0.04                            Riman(8)
   ball    pahad  7         0.03                   rupa(6), ashim(1)
bakulla      cha  7         0.03                             rupa(7)
bakulla   sombar  7         0.03                   Alin(6), ashim(1)
     ma    khusi  7         0.04                            Riman(7)
  khusi       ka  6         0.03                  ashim(5), Riman(1)
    aap   sombar  6         0.03                Krishna(4), Riman(2)
  teeto khanchhu  5         0.02                 rupa(4), abishek(1)

Person x sign cells with recall < 0.7: 26
         Riman / ma             recall 0.00
          rupa / ja             recall 0.00
          rupa / ka             recall 0.00
          rupa / khusi          recall 0.00
         Riman / buwa           recall 0.10
          rupa / bakulla        recall 0.10
         Biraj / ma             recall 0.20
         Biraj / pahad          recall 0.20
        Pratik / baliyo         recall 0.20
         ashim / khusi          recall 0.30
          Alin / bakulla        recall 0.40
       Krishna / ka             recall 0.40
          rupa / ball           recall 0.40
       Nishant / ma             recall 0.50
     Sudarshan / ka             recall 0.50

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
  person  finger_agreement  wrist_agreement
   ashim             0.391            0.921
 Krishna             0.407            0.962
   Riman             0.419            0.957
  Yogesh             0.610            0.958
 abishek             0.616            0.951
    rupa             0.616            0.945
   Nigah             0.666            0.941
samridhi             0.692            0.958

Signs that people perform most differently from each other (finger waveform):
    sign  finger_agreement  wrist_agreement
 janchhu             0.319            0.978
  hariyo             0.383            0.971
   pahad             0.507            0.960
    ball             0.527            0.925
   khusi             0.603            0.966
   teeto             0.631            0.935
khanchhu             0.657            0.948
    idle             0.691            0.974

Feature-space outlier people (distance of the person's average sign profile from the group median):
  person  distance     z
   ashim     6.606 2.352
 Krishna     5.721 1.668
 Mashiha     5.211 1.275
    rupa     4.604 0.806
   Nigah     4.541 0.757
Swastika     4.512 0.735

Person-ID accuracy from features: 0.78 (chance 0.05). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.603  2p:0.795  3p:0.868  4p:0.876  5p:0.893  6p:0.902  8p:0.921  10p:0.924  12p:0.937  16p:0.939  19p:0.942
  gain over the last two steps (12 -> 19 people): +0.47 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 19p:0.947  40p:0.964  60p:0.971  100p:0.978

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.937  2rep:0.940  3rep:0.938  4rep:0.939  5rep:0.939  6rep:0.944  8rep:0.943  10rep:0.942
  -> within 0.5 pp of the best value from 2 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 93.6% mean per-person accuracy (95% CI 90.5% to 96.1%), worst person 74.0%, chance 5.0%.
   -> some people are clearly harder (rupa, ashim, Riman). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 3 people have >30% of files with more than 3 glitch frames (Biraj, Pujan, Yogesh). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
   Legacy files: 954. Mixed old/new collection is a confound (person x firmware x calibration). Record every NEW person with collector v2 only.
3. WEAK SIGNS (LOPO F1 < 0.90): ma, ka, khanchhu. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 2.8 pp, person std 6.6 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +0.47 pp. Flattening: returns are diminishing.
5. REPETITIONS: ~2 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.938 | oracle 0.952. The oracle is an upper bound, not a deployable result.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
