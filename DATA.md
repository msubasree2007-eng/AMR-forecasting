# Data provenance

All inputs are public. Raw files are not redistributed in this repository. For each input: where it comes from,
how it was obtained, what the code expects, and how to check you have the same file.

Fields marked <<FILL>> must be completed by the author from the original downloads before archiving.

## 1. Resistance data (primary) - ECDC Surveillance Atlas, EARS-Net

| Item | Value |
|---|---|
| Source | ECDC Surveillance Atlas of Infectious Diseases, EARS-Net. https://atlas.ecdc.europa.eu/public/index.aspx |
| Download date | <<FILL: DD Month YYYY>> |
| Export steps | <<FILL: disease/health topic, indicators selected, population (pathogen-drug) list, countries, years 2000-2024, export format>> |
| File name expected by the code | `ECDC_surveillance_data_Antimicrobial_resistance__1_.csv` (UTF-8 with BOM) |
| Records in the export | 90,367 |
| Contents | 29 pathogen-drug combinations (8 pathogens), 30 EU/EEA countries, 2000-2024; invasive (blood or cerebrospinal fluid) isolates |
| Columns used | `Indicator`, `NumValue`, `Time`, `Population`, `RegionName` |
| Indicators used | `R - resistant isolates, percentage` (resistance) and `Total tested isolates` (denominator) |
| SHA-256 of the file | <<FILL: output of `sha256sum` on the file used>> |
| Case definition | ECDC EARS-Net definitions as in the ECDC Annual Epidemiological Report (reference 2 in the manuscript); K. pneumoniae carbapenems = imipenem or meropenem resistance, "R" only |

Loading rules (in `amr_core.py: load_matrices`): data are cut at the last allowed year before anything else is
used; observations with fewer than 30 tested isolates are removed; the analysis starts in 2005.
Sanity checks after loading 2005-2018 (printed by `step2_eda.py`): 10,139 observations, 29 combinations,
30 countries, 843 series.

## 2. Antibiotic consumption - ESAC-Net

| Item | Value |
|---|---|
| Source | ECDC Antimicrobial consumption database (ESAC-Net), total care (community plus hospital), DDD per 1,000 inhabitants per day. https://www.ecdc.europa.eu/en/antimicrobial-consumption/surveillance-and-disease-data/database |
| Download date | <<FILL>> |
| Export steps | <<FILL: dashboard settings, ATC groups, countries, years 1997-2024>> |
| Years and countries | 1997-2024, 30 countries |
| ATC groups used | J01 (all systemic antibacterials); carbapenems J01DH; fluoroquinolones J01MA; aminoglycosides J01G; third-generation cephalosporins and ceftazidime J01DD; macrolides J01FA; vancomycin J01XA; aminopenicillins J01CA. Piperacillin-tazobactam (J01CR) was excluded as a weak match. |
| File name expected by `step4_consumption_test.py` | `ESAC_Net_consumption_clean_v2.csv` (columns include `Year`, `DDD_clean_B` primary, `DDD_clean_A`, `DDD_raw`) |
| Cleaning rule | A country-year is set to missing for all drug groups if the J01 total is flagged (a zero, or an isolated value more than 35% away from both neighbouring years in the same direction) or any group is exactly zero. Five country-years were removed from 2005 on (Belgium 2006, Cyprus 2011, Cyprus 2023, Iceland 2010, Latvia 2011). A class-level version and no cleaning were sensitivity runs (`DDD_clean_A`, `DDD_raw`). |
| Cleaning code | <<FILL: upload the script that turns the raw export into `ESAC_Net_consumption_clean_v2.csv`, or upload the cleaned file itself (derived data, check ECDC reuse terms)>> |
| SHA-256 of the cleaned file | <<FILL>> |
| Inclusion | countries with at least 8 clean total-care years in 2005-2018 (23 of 30) |

## 3. Genomic case study (H3) - NCBI Pathogen Detection and WHO GLASS

| Item | Value |
|---|---|
| Genomic source | NCBI Pathogen Detection isolate exports for Klebsiella pneumoniae. https://www.ncbi.nlm.nih.gov/pathogens |
| Export date | <<FILL>> |
| Export steps | <<FILL: organism group, columns, file or FTP path>> |
| Records | 136,299 isolates; AMRFinderPlus gene calls, collection date, location, isolation source |
| Filters | isolates collected before 1990 removed (n=33); screening or carriage sources removed (feces, rectal, stool, perianal); country parsed from the location text; country-years with fewer than 30 isolates dropped without interpolation |
| Features per country-year | share of isolates carrying blaKPC, blaNDM, blaOXA-48, blaOXA-181, blaOXA-232, blaIMP, blaVIM; any carbapenemase; ompK35/ompK36 lesions; ESBL/AmpC genes; Shannon diversity of all AMR genes detected |
| Phenotypic target | EARS-Net K. pneumoniae carbapenem resistance for EU/EEA countries; WHO GLASS bloodstream meropenem resistance 2018-2023 for India and South Africa (where EARS-Net does not apply). https://worldhealthorg.shinyapps.io/glass-dashboard |
| GLASS download date and steps | <<FILL>> |
| Panel size | 114 one-year-ahead pairs from 21 countries (exploratory) |
| Script and derived panel | <<FILL: script name(s) and the derived country-year panel file; these are NOT in the repository yet>> |

## Checksums

Run on each file you used and paste the results into the tables above:

```
sha256sum ECDC_surveillance_data_Antimicrobial_resistance__1_.csv ESAC_Net_consumption_clean_v2.csv
```
