# What to look for:
1. _datastic/iteration2.py_ explores how to load and process relevant datasets from kaggle.
2. _datastic/iteration3.py_ does the same for the easySHARE panel survey (SHARE account needed; put the downloaded .dta file in _datastic/data/_).
3. _scraping/Tover1_scraping.ipynb_ shows our initial attempt for scraping a website using BeautifulSoup.
4. _datagen/_ is **sdg**, a synthetic sensor-data generator with a browser interface. See below.

# datagen: download, try and update

1. **Download it once** (you need access to this repository):
   - with [GitHub Desktop](https://desktop.github.com): *File → Clone repository → dvaud/tover*, or
   - in a terminal: `gh repo clone dvaud/tover` (or `git clone https://github.com/dvaud/tover`).
2. **Start it** by double-clicking the start file in the `datagen` folder:
   - macOS: `Start datagen.command` (the first time, right-click → *Open* if macOS warns about it)
   - Windows: `Start datagen.bat`
   - Linux: `./start.sh`

   The first start installs everything it needs (a few minutes); after that it opens in your browser in seconds.
3. **Update it** with the **Update to latest version** button at the bottom of the app's sidebar. It downloads
   the newest version and restarts the app. Your own scenarios and datasets are kept.

A copy downloaded as a ZIP works, but cannot update itself; download it with step 1 instead. More in
[datagen/README.md](datagen/README.md).
