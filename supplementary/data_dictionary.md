# Data Dictionary (distributed with the analysis code)

Criterion-group data dictionary for the pre-transformation decision matrix
(54 independent units, 311 original sub-criteria, 284 retained after screening).
Direction counts are computed from the criterion-direction vector of the decision
matrix. "Benefit" means a higher value is more favourable; "cost" means a lower
value is more favourable. Availability marks whether the underlying layer can be
shared openly or is restricted by municipal or personal-data limits. The machine
readable version is `supplementary/data_dictionary.csv`.

| Main criterion | Orig./Ret. | Representative variables | Source | Period | Format / geometry | GIS or data operation | Direction (benefit/cost) | Availability |
|---|---|---|---|---|---|---|---|---|
| Physical Characteristics | 17 / 14 | Building class, building age, depreciation rate and value, building and wall area, wall value, land value, outbuilding, floor count, land use | Esenler Municipality / Urban Transformation Dept. (Eskon summary tables) | Project period | Tabular `.xlsx`, parcel/building vector | Attribute integration, parcel and building linkage | 1 benefit / 16 cost | Restricted (owner-linked) |
| Accessibility to Urban Functions | 203 / 203 | Proximity to education, health, religious, administrative, fire, sports, socio-cultural, industrial, commercial, parking, cemetery, residential, and green areas | OpenStreetMap, Istanbul open data | Project period | Vector points/polygons | Euclidean and buffer proximity, distance surfaces | 0 benefit / 203 cost | Public (derived) |
| Transportation, Communication and Integration | 38 / 38 | Main, secondary and tertiary roads, bus terminal, rail systems, IETT stops, pedestrian and cycling networks | Esenler Municipality, OSM | Project period | Network dataset | Network distance and service-area analysis | 14 benefit / 24 cost | Public / restricted (mixed) |
| Economic Characteristics | 8 / 3 | Land appraisal unit cost, construction unit cost, construction cost index, land market value, weighted credit interest, housing unit prices, housing-commercial price index, sectoral inflation expectation | CBRT EVDS, Esenler Municipality | 2024--2025 | Tabular | Time-series harmonisation, index integration | 0 benefit / 8 cost | Public (index) / restricted (parcel value) |
| Environmental Characteristics | 14 / 12 | Environmental-visual values, landscape (tree species and value), visual permeability, light, noise, ecological corridor and area design | OSM, ground survey | Project period | Vector, raster | Proximity, buffer, visibility analysis | 6 benefit / 8 cost | Public (derived) |
| Climatic Conditions | 12 / 8 | Air quality (CO, NO, NO2, NOx, O3, PM10, PM2.5, SO2), temperature, pressure, humidity, precipitation | Ministry of Environment, Climate Change (meteorology) | Project period | Raster | Interpolation (IDW), temporal aggregation, unit assignment | 7 benefit / 5 cost | Public |
| Geological Infrastructure | 2 / 1 | Proximity to the North Anatolian Fault, lithological structure | Institutional geological layers | Project period | Vector, raster | Overlay, distance to fault | 0 benefit / 2 cost | Public |
| Geomorphological Characteristics | 3 / 3 | Slope, aspect, elevation | Digital elevation model | Project period | Raster | Terrain analysis | 1 benefit / 2 cost | Public |
| Socio-Demographic Characteristics | 3 / 1 | Population density, household density, socio-cultural facility | National statistics, municipality | Project period | Tabular, vector | Unit-level assignment | 0 benefit / 3 cost | Public (aggregate) / restricted |
| Protected Area Functions | 4 / 0 | Agricultural land, natural conservation, urban and archaeological conservation sites | Institutional planning layers | Project period | Vector | Overlay | 0 benefit / 4 cost | Public |
| Energy Management | 4 / 1 | Wind corridors, insolation, heat, solar potential | Meteorological and institutional layers | Project period | Raster | Interpolation, overlay | 1 benefit / 3 cost | Public |
| Waste Management and Recycling | 1 / 0 | Waste conversion, industrial and domestic waste | Institutional layers | Project period | Vector / tabular | Overlay | 0 benefit / 1 cost | Public |
| Disaster Management | 1 / 0 | Flood-risk maps | Institutional hazard layers | Project period | Raster | Overlay | 0 benefit / 1 cost | Public |
| Sustainable Living | 1 / 0 | Zero poverty | Institutional / policy layer | Project period | Tabular | Unit-level assignment | 1 benefit / 0 cost | Public (aggregate) |

Notes. Four groups (Disaster Management, Sustainable Living, Protected Area
Functions, Waste Management and Recycling) contain only constant variables in the
local matrix and are excluded from the screened TOPSIS calculation. Accessibility
proximity variables are treated as cost because shorter distance to an urban
function is more favourable. The restricted layers, mainly owner-linked building
and parcel attributes and precise parcel value, cannot be redistributed; the
derived, de-identified decision matrix can.
