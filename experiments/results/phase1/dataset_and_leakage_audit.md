# Phase 0/1(e) dataset & leakage audit

- Status: **FAIL**
- Data dir: `/home/raghav/molwarp/data`
- Processed dir present: `True`
- HARTREE_TO_EV: `27.211386245988`
- Direct locked-test reads: **none**

## File hashes & split sizes

| file | rows | bytes | sha256 |
| --- | ---: | ---: | --- |
| `macrocycles/all.parquet` | 33762 | 3549997 | `7776c9f177d84d43dbfe6f7a87cb732b5d2760f82d443ce0b3fff29273f8db9c` |
| `macrocycles/train.parquet` | 24106 | 2528796 | `e34dd0748a9ec62a682c8fe2ec7cf90bb30e1a08f2d0ce5632226c2c3cb9d548` |
| `macrocycles/val.parquet` | 4883 | 614425 | `c9cbc116a0299c91931b7d4c3e5bdf9bd503607924149a1ead1bab60db1ae355` |
| `qm9/train.parquet` | 100218 | 14648517 | `1c9328f1860b1c84872bdee610ed2693ca72ccb46ef4ac058d6314841a254446` |
| `qm9/train_standard.parquet` | 105999 | 15544186 | `d9dd67f199db7e3417c6a1d1b7bef82410f95c1a9713cc29e60166ac74c4a49d` |
| `qm9/val.parquet` | 12527 | 2120036 | `c783dcdd53af2d16a3079bab75512c242d8de796ae7708e0c95d6a22d95620ff` |
| `qm9/val_standard.parquet` | 9636 | 1676577 | `494742f05e648bd16c52cfcb7262834dd0585711bbe6d97e858882c04d680f9e` |
| `qm9_c7h10o2/train.parquet` | 4635 | 770333 | `aef46e643020932d177830f0b917d841d46f97967ada98687b3a5046d6ac3212` |
| `qm9_c7h10o2/val.parquet` | 579 | 126779 | `ccdd14159645ef33cdb577ed65722ba0a2618847d227acf7c71fff1ce3320fb8` |
| `zinc250k/train.parquet` | 198213 | 15986763 | `bd64c8944684ff3dd29b3b74bc6b099fc905c219435d7cba9a3d5c8a5bf7e64c` |
| `zinc250k/val.parquet` | 24777 | 2688286 | `f9a7f1a91f81bc654bc62c115b15cee16b59c70bc7cf26c02ba2b21d75e01b61` |

## QM9 eV-unit integrity

| file | rows | zero NaNs | ratio exact | synthetic rows | pass |
| --- | ---: | :---: | :---: | ---: | :---: |
| `qm9/train.parquet` | 100218 | True | False | 0 | False |
| `qm9/val.parquet` | 12527 | True | False | 0 | False |
| `qm9/train_standard.parquet` | 105999 | True | False | 0 | False |
| `qm9/val_standard.parquet` | 9636 | True | False | 0 | False |
| `qm9_c7h10o2/train.parquet` | 4635 | True | False | 0 | False |
| `qm9_c7h10o2/val.parquet` | 579 | True | True | 0 | True |

## Cross-split leakage

| dataset | train | val | InChIKey overlap | scaffold overlap | random | pass |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| qm9_scaffold | 100218 | 12527 | 0 | 0 | False | True |
| qm9_c7h10o2 | 4635 | 579 | 0 | 0 | False | True |
| zinc250k | 198213 | 24777 | 0 | 0 | False | True |
| macrocycles | 24106 | 4883 | 0 | 0 | False | True |
| qm9_standard | 105999 | 9636 | 0 | 1626 | True | True |

## Stereoisomer preservation

| dataset | rows | stereo rows | groups | collapsed | pass |
| --- | ---: | ---: | ---: | ---: | :---: |
| qm9_scaffold | 112745 | 85327 | 112489 | 0 | True |
| qm9_c7h10o2 | 5214 | 4872 | 5211 | 0 | True |
| zinc250k | 222990 | 140645 | 222990 | 0 | True |
| macrocycles | 28989 | 19353 | 28989 | 0 | True |
| qm9_standard | 115635 | 86983 | 115403 | 0 | True |

## Phase 1(e) vocabulary & merge leakage

- Track B train molecules: 204 (134 unique scaffolds)
- Default BPE corpus molecules: 82 (26 unique scaffolds)

| dataset | val rows | TrackB InChIKey | TrackB scaffold | default InChIKey | default scaffold | leaked scaffolds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qm9_scaffold | 12527 | 8 | 5 | 4 | 1 | 5 |
| qm9_c7h10o2 | 579 | 0 | 0 | 0 | 0 | 0 |
| zinc250k | 24777 | 0 | 1 | 0 | 0 | 1 |
| macrocycles | 4883 | 0 | 0 | 0 | 0 | 0 |

- Frozen `_MIXED_FRAGMENTS` in leaked scaffolds: 31/300
- Default `spe` merges in leaked scaffolds: 50/363
- Default `ape` merges in leaked scaffolds: 50/382
- Default `smirk_gpe` merges in leaked scaffolds: 50/234

## W* / fertility delta (default vs train-only refit)

| dataset | arm | fertility default | fertility refit | Δfertility | W* default | W* refit | ΔW* |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qm9_scaffold | molwarp | 1.002778 | 0.880982 | 0.121796 | 0.318042 | 0.318176 | -0.000134 |
| qm9_scaffold | spe | 1.040486 | 0.468641 | 0.571845 | 0.348458 | 0.181824 | 0.166634 |
| qm9_scaffold | ape | 1.045853 | 0.517361 | 0.528492 | 0.341541 | 0.202220 | 0.139320 |
| qm9_scaffold | smirk_gpe | 1.235804 | 0.744157 | 0.491647 | 0.399173 | 0.305841 | 0.093332 |
| qm9_c7h10o2 | molwarp | 0.773333 | 0.740556 | 0.032778 | 0.298663 | 0.277953 | 0.020709 |
| qm9_c7h10o2 | spe | 0.986667 | 0.380556 | 0.606111 | 0.348005 | 0.131645 | 0.216361 |
| qm9_c7h10o2 | ape | 0.939444 | 0.431111 | 0.508333 | 0.336459 | 0.152799 | 0.183659 |
| qm9_c7h10o2 | smirk_gpe | 1.075000 | 0.584444 | 0.490556 | 0.371901 | 0.229950 | 0.141951 |
| zinc250k | molwarp | 0.697903 | 0.677099 | 0.020804 | 0.434849 | 0.434695 | 0.000154 |
| zinc250k | spe | 0.709143 | 0.358232 | 0.350910 | 0.433156 | 0.361412 | 0.071744 |
| zinc250k | ape | 0.728072 | 0.393145 | 0.334927 | 0.433719 | 0.373668 | 0.060052 |
| zinc250k | smirk_gpe | 0.979740 | 0.708505 | 0.271235 | 0.455810 | 0.434123 | 0.021687 |
| macrocycles | molwarp | 0.686207 | 0.667130 | 0.019077 | 0.440880 | 0.438964 | 0.001916 |
| macrocycles | spe | 0.690385 | 0.351886 | 0.338499 | 0.437228 | 0.366279 | 0.070948 |
| macrocycles | ape | 0.709683 | 0.382606 | 0.327077 | 0.438692 | 0.375125 | 0.063567 |
| macrocycles | smirk_gpe | 1.000784 | 0.734977 | 0.265807 | 0.462291 | 0.444245 | 0.018046 |
