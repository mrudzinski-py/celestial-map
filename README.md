[![Python Compatibility](https://img.shields.io/badge/version-1.0-blue.svg)]()
[![Python Compatibility](https://img.shields.io/badge/python-3.12%2B-orange.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/mrudzinski-py/celestial-map/blob/main/LICENSE)
[![GitHub Downloads (total)](https://img.shields.io/github/downloads/mrudzinski-py/celestial-map-unsigned/total.svg)]()


# Celestial Map

This script generates a nearly all-sky map using a Mercator projection via Cartopy and Matplotlib. Bounded between -75° and +75° declination, it visualizes roughly 96.6% of the celestial sphere. Stellar data are sourced from the Yale Bright Star Catalogue, with naked-eye stars plotted alongside the calculated positions of the Sun, Moon, and planets. Developed and tested on Windows with Python 3.12 at a screen resolution of 1920 × 1080.

<img src="./assets/screenshot.png" alt="Python Celestial Map showing stars, constellations, planets, and celestial reference lines" width="1401" height="975">

## Key Features Displayed:
* Stars and constellations
* Constellation boundaries and labels
* Celestial coordinate reference lines (equator, ecliptic, and galactic plane)
* Deep sky objects (selection)
* The Sun, Moon, and planets
* Astronomical data with coordinates, elongations, magnitudes, distances, and constellation information.
  
## Requirements
Requirements are listed in [requirements.txt](https://github.com/mrudzinski-py/celestial-map-mercator-projection/blob/main/requirements.txt)

## Accuracy / Limitations
This program is intended primarily for educational and visualization purposes and should not be considered a high-precision astrometric package.  

>[!IMPORTANT]
>The application layout is currently optimized for a screen resolution of **1920 × 1080**. Other resolutions have not been fully tested and may cause display or layout issues.

The Mercator projection preserves local angles but introduces increasing scale and area distortion toward the celestial poles.  
Midnight indicator (antisolar right ascension) is intended as an intuitive indication of the midnight sky, rather than a precise current meridian.  
Moon phases: these are approximate, image-based phase classifications rather than exact times of the principal lunar phases.

## Installation & Setup (Windows)

Here is the complete step-by-step process:  

### Step 1: Download or Clone the Repository

* **Method A: Use Git**
   
    Open your command prompt or terminal and run the clone command followed by the repository URL:  
  * Move into the folder where you want to save the project
    
  ```cd path/to/your/folder```
  
  * Clone this repository to your local machine using [Git](https://git-scm.com/)
   
  ```git clone https://github.com/mrudzinski-py/celestial-map.git```

* **Method B: Download ZIP**
 
    Go to the repository page on GitHub, click the green **Code** button, and select **Download ZIP**. Once downloaded, extract the ZIP file into a folder on your computer

### Step 2: Navigate into the Project Folder
Use the cd command to enter the downloaded project directory:

 ```cd celestial-map```
 
Windows users should substitute their actual directory paths.

### Step 3: Set Up a Virtual Environment (Optional but Recommended)
Isolated environments keep your global Python installation clean.

* **Create the environment:**
  
  ```python -m venv venv```
  
* **Activate it:**
  
  ```venv\Scripts\activate```

Windows PowerShell users may need ```venv\Scripts\Activate.ps1```, subject to their execution policy.
  
### Step 4: Install the Required Dependencies

Install all required libraries (such as Skyfield, Matplotlib, Astropy, and Cartopy) directly from the `requirements.txt` file:

```pip install -r requirements.txt```

> [!TIP]
> Because **Cartopy** relies on C-libraries (like Proj and GEOS) for map projections, installing it via pip on Windows can sometimes throw compiler errors if the system lacks those libraries.
> If you run into issues installing cartopy via pip, we recommend installing the pre-compiled binary wheel or using a
> **Conda** environment.

### Step 5: Run the Application
Execute the main script to launch the application:

```python main.py```

> [!NOTE]  
> On your very first launch, the Skyfield library will automatically download the planetary ephemeris file (de421.bsp) into your configured ephemeris folder. This download is roughly 16 MB and happens only once; subsequent launches will load the local file instantly.

## Acknowledgements & Data Credits

**This project uses:**
* **[Skyfield](https://rhodesmill.org/skyfield/)** – astronomical ephemeris and coordinate calculations.  
  Special thanks to Brandon Rhodes and the Skyfield contributors for making professional-grade astronomical        calculations accessible through Python.
* **[Astropy](https://www.astropy.org/)** – astronomical coordinate transformations
* **[Cartopy](https://scitools.org.uk)** - celestial map projection and coordinate transformations for plotting.
* **[NumPy](https://numpy.org/)** - numerical calculations
* **[Pandas](https://pandas.pydata.org/)** - used for loading, filtering, and processing stellar catalog data
* **[Matplotlib](https://matplotlib.org/)** - visualization
* **[Pillow (PIL fork)](https://pypi.org/project/pillow/)** - used for lunar images.

The data files required to run this application are located in the **/assets** directory.

* **Bright Star Catalogue (BSC5):** Hoffleit & Warren (1991), obtained from the [Centre de Données astronomiques de Strasbourg (CDS) / VizieR archive (Catalog V/50)](http://cdsarc.u-strasbg.fr/viz-bin/Cat?V/50).
Provides the underlying coordinate, name, and magnitude metadata for the program's visible stars. This project has made use of the VizieR catalogue access tool, CDS, Strasbourg, France (DOI: [10.26093/cds/vizier](https://doi.org/10.26093/cds/vizier)).

* **Constellation Boundaries:** Based on official data from the [International Astronomical Union (IAU)](https://iau.org), originally delimited by Eugène Delporte in 1930. The data ([The Constellations](https://www.iau.org/IAU/IAU/Astronomy-FAQs/Constellations.aspx#88) - see Note) was modified for this program by converting Right Ascension from HMS format (HH MM SS.ssss) to Decimal Hours (HH.hhhh), and redundant overlapping edge lines were removed to optimize real-time rendering. The IAU source material used for this file is provided under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.
> [!NOTE]
> The IAU website appears to be undergoing modifications, and links to the original constellation boundary coordinate files are currently inaccessible (502 Bad Gateway). The data used in this program were obtained from the IAU website earlier in 2026, when these resources were fully accessible.

* **Constellation Line Data** are based on [ConstellationLines](https://github.com/MarcvdSluys/ConstellationLines)
by Marc van der Sluys. Copyright © 2005–2023 Marc van der Sluys, [hemel.waarnemen.com](https://hemel.waarnemen.com/). 
DOI: [10.5281/zenodo.10397192](https://zenodo.org/records/10401591). The data are used under the [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/) license. The original constellation-line data are used without modification.
This program reads the BSC/HR star identifiers from the data and handles
map-projection details, including the 0h/24h right-ascension discontinuity,
during plotting.
 
* **JPL DE421 Ephemeris**: Celestial positions are calculated using the **JPL DE421 planetary and lunar ephemeris** (de421.bsp), produced by the NASA Jet Propulsion Laboratory (JPL).\
*Citation:* Folkner, W. M., Williams, J. G., & Boggs, D. H. (2008). *The Planetary and Lunar Ephemeris DE421*. JPL Interoffice Memorandum 343R-08-002.

* **Moon Phase Graphics**: Created specifically for this project using Python. The images were subsequently edited and optimized for display on the celestial map.
  
* **Milky Way Outline**: An approximate representation compiled by the author from multiple astronomical references.

* **Deep Sky Objects:** This application uses a curated selection of prominent deep-sky objects from the Messier, NGC, and IC catalogs, compiled by the author from multiple astronomical references.

## License
The Python source code in this project is licensed under the  [MIT License](LICENSE).

The original third-party data files retain their
respective licenses. In particular, ConstellationLines.dat is Copyright © 2005–2023 Marc van der Sluys and is licensed under
CC BY-SA 4.0.  

The IAU source material used for const_boundaries.txt is provided under CC BY 4.0.    
See the Acknowledgements & Data Credits section above.


  
