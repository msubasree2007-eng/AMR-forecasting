# Data provenance

All inputs are public. Raw files are not redistributed in this repository. For each input: where it comes from,
how it was obtained, what the code expects, and how to check you have the same file.

Fields marked <<FILL>> must be completed by the author from the original downloads before archiving. Before redistributing any raw file, check the reuse terms of ECDC, WHO and NCBI.

## 1. Resistance data (primary) - ECDC Surveillance Atlas, EARS-Net

| Item | Value |
|---|---|
| Source | ECDC Surveillance Atlas of Infectious Diseases, EARS-Net. https://atlas.ecdc.europa.eu/public/index.aspx |
| Download date | 26 September 2026 |
| Export steps | Atlas, health topic "Antimicrobial resistance"; all indicators, all populations (pathogen-drug entries), all countries, years 2000-2024; export as CSV. <<FILL: exact button names / menu path, if you want them recorded>> |
| File name expected by the code | `ECDC_surveillance_data_Antimicrobial_resistance__1_.csv` (UTF-8 with BOM) |
| Records in the export | 90,367 |
| Contents | 90,367 rows by 9 columns; 8 indicators; 38 populations (30 pathogen-drug entries, of which 29 carry the percentage-resistant indicator and are used, plus 8 data-quality entries); 8 pathogens; 31 regions (30 with percentage values; Liechtenstein has none); years 2000-2024; invasive (blood or cerebrospinal fluid) isolates. S. pneumoniae penicillins reports the non-wild-type percentage and is excluded. |
| Columns used | `Indicator`, `NumValue`, `Time`, `Population`, `RegionName` |
| Indicators used | `R - resistant isolates, percentage` (resistance) and `Total tested isolates` (denominator) |
| SHA-256 of the file | `4983ca25e8a07a25fca992c5a4fa25717dc40fa1c641bb55e4daa975823453cf` |
| Case definition | ECDC EARS-Net definitions as in the ECDC Annual Epidemiological Report (reference 2 in the manuscript); K. pneumoniae carbapenems = imipenem or meropenem resistance, "R" only |

Loading rules (in `amr_core.py: load_matrices`): data are cut at the last allowed year before anything else is
used; observations with fewer than 30 tested isolates are removed; the analysis starts in 2005.
Sanity checks after loading 2005-2018 (printed by `step2_eda.py`): 10,139 observations, 29 combinations,
30 countries, 843 series.

## 2. Antibiotic consumption - ESAC-Net

| Item | Value |
|---|---|
| Source | ECDC Antimicrobial consumption database (ESAC-Net), total care (community plus hospital), DDD per 1,000 inhabitants per day. https://www.ecdc.europa.eu/en/antimicrobial-consumption/surveillance-and-disease-data/database |
| Download date | 12-13 October 2026 (final files 13 October 2026) |
| Export steps | One export per ATC group (J01, J01CA, J01CR, J01DD, J01DH, J01FA, J01G, J01MA, J01XA). Each export is limited to 29 countries, so the group files omit Slovenia and the J01 total omits Slovakia; these were exported separately (7 single-country Slovenia files, 1 Slovakia J01 file) and merged. J01CR for Slovenia was not exported. Most files are long format (Year, Country, DDD); the J01CR and J01G files are wide with an extra "EU/EEA crude population-weighted mean" column that the cleaning script drops. <<FILL: dashboard settings (sector = total care, ATC level, measure), exact button names>> |
| Years and countries | 1997-2024, 30 countries |
| ATC groups used | J01 (all systemic antibacterials); carbapenems J01DH; fluoroquinolones J01MA; aminoglycosides J01G; third-generation cephalosporins and ceftazidime J01DD; macrolides J01FA; vancomycin J01XA; aminopenicillins J01CA. Piperacillin-tazobactam (J01CR) was excluded as a weak match. |
| File name expected by `step4_consumption_test.py` | `ESAC_Net_consumption_clean_v2.csv` (columns include `Year`, `DDD_clean_B` primary, `DDD_clean_A`, `DDD_raw`) |
| Cleaning rule | A country-year is set to missing for all drug groups if the J01 total is flagged (a zero, or an isolated value more than 35% away from both neighbouring years in the same direction) or any group is exactly zero. Five country-years were removed from 2005 on (Belgium 2006, Cyprus 2011, Cyprus 2023, Iceland 2010, Latvia 2011). A class-level version and no cleaning were sensitivity runs (`DDD_clean_A`, `DDD_raw`). |
| Cleaning code | <<FILL: upload the script that turns the raw export into `ESAC_Net_consumption_clean_v2.csv`, or upload the cleaned file itself (derived data, check ECDC reuse terms)>> |
| SHA-256 of the cleaned file | begins `834dbcdd`. <<FILL: paste the full 64-character value from `sha256sum`>> |
| Inclusion | countries with at least 8 clean total-care years in 2005-2018 (23 of 30) |

## 3. Genomic case study (H3) - NCBI Pathogen Detection and WHO GLASS

| Item | Value |
|---|---|
| Genomic source | NCBI Pathogen Detection isolate exports for Klebsiella pneumoniae. https://www.ncbi.nlm.nih.gov/pathogens |
| Export date | 26 September 2026 |
| Export steps | <<FILL: Isolates Browser filters (organism group, date range), the "Choose Columns" list including Collection date, and the export date shown above. NCBI's database changes daily, so the export date identifies the snapshot.>> |
| Records | 136,299 isolates; AMRFinderPlus gene calls, collection date, location, isolation source |
| Filters | isolates collected before 1990 removed (n=33); screening or carriage sources removed (feces, rectal, stool, perianal); country parsed from the location text; country-years with fewer than 30 isolates dropped without interpolation |
| Features per country-year | share of isolates carrying blaKPC, blaNDM, blaOXA-48, blaOXA-181, blaOXA-232, blaIMP, blaVIM; any carbapenemase; ompK35/ompK36 lesions; ESBL/AmpC genes; Shannon diversity of all AMR genes detected |
| Phenotypic target | EARS-Net K. pneumoniae carbapenem resistance for EU/EEA countries; WHO GLASS bloodstream meropenem resistance 2018-2023 for India and South Africa (where EARS-Net does not apply). https://worldhealthorg.shinyapps.io/glass-dashboard |
| GLASS download date and steps | <<FILL: download date>>. GLASS dashboard, bloodstream infections, Klebsiella pneumoniae, region filter "All"; country-level table with Iso3, CountryTerritoryArea, WHORegionName, Year, Specimen, PathogenName, AbTargets, TotalSpecimenIsolates, InterpretableAST, Resistant, PercentResistant. **The meropenem series for South Africa and India (`glass_meropenem_south_africa_india.csv`) was transcribed from the dashboard table. Re-export meropenem as a file, run it through `h3_build_panel.py`, and confirm identical values before archiving.** |
| Panel size | 114 one-year-ahead pairs from 21 countries (exploratory) |
| Script and derived panel | <<FILL: script name(s) and the derived country-year panel file; these are NOT in the repository yet>> |

## Checksums

Run on each file you used and paste the results into the tables above:

```
sha256sum ECDC_surveillance_data_Antimicrobial_resistance__1_.csv ESAC_Net_consumption_clean_v2.csv
```

For the ECDC file the expected value is `4983ca25e8a07a25fca992c5a4fa25717dc40fa1c641bb55e4daa975823453cf`.

```
```
