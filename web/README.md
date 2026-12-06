# bach21 on the web

The GUI as a web page, for **https://amarinescu.ro/bach/**: write the opening of a melody on a staff, let
the network continue it in Bach's manner, watch the new music appear as sheet music, listen to it, and
save it as MIDI, MusicXML and a JSON record. It does what the window of `gui\step 4 - run_gui.bat` does,
and it writes the same music: the same seed phrase, settings and variation give the same piece, note for
note, on the page, in the window and in `bach21.exe`.

Everything runs in the visitor's browser. The network composes in WebAssembly, the score is engraved on
the page, the violin sound is made by the browser's Web Audio, and the files are written in the browser.
So the page needs no server program of its own: it is a folder of ordinary files that goes next to
WordPress's files on the shared hosting at simplenet.ro. Nothing a visitor writes leaves their
computer, and the page sets no cookies and loads nothing from other sites.

Below the composing tools the page is to read: what bach21 is, how to use it, and the research it comes
from, the two earlier networks Bach 2.0 (2019) and Bach 2.7 (2020) with their film, sheet music, recording
and downloads, and the three papers. That part holds what the WordPress page "Bach" at the same address
used to say (see [The page's texts](#the-pages-texts-and-the-earlier-work)).

## Contents

- [Building it](#building-it)
- [Looking at it before uploading](#looking-at-it-before-uploading)
- [Uploading it to amarinescu.ro](#uploading-it-to-amarinescuro)
- [Search engines and sharing](#search-engines-and-sharing)
- [The page's texts and the earlier work](#the-pages-texts-and-the-earlier-work)
- [Settings: site.ini](#settings-siteini)
- [What is in the folder](#what-is-in-the-folder)
- [How it works](#how-it-works)
- [Browsers](#browsers)
- [Tests](#tests)
- [Files](#files)
- [Troubleshooting](#troubleshooting)

## Building it

Train first (`step 2 - train_bach_violin.bat` in the project folder): every model the GUI lists goes onto
the page. Then double-click **`web\step 6 - build_web.bat`**.

The first time, it installs two small packages into the project's environment (fontTools and Brotli,
listed in `web\build_requirements.txt`, about 5 MB) and, if steps 4 or 5 have not done so yet, the GUI's
package, whose drawing code makes the page's icons. The build itself takes under a minute. It writes:

- `web\dist\bach\`: the page, the folder to upload;
- `web\dist\bach.zip`: the same folder in one file, which is easier to upload through a web file manager.

The page is about 0.6 MB plus about 2.5 MB per model. A visitor's browser loads the model they compose
with once; after that it comes from the browser's cache.

When the script is double-clicked, it asks at the end whether to show the page in the browser (see the
next section). From a terminal it takes options; put its name in quotes, because it contains spaces:

```bat
"web\step 6 - build_web.bat" --serve          rem build, then show the page in the browser
"web\step 6 - build_web.bat" --serve-only     rem only show the last build again
"web\step 6 - build_web.bat" --no-check       rem skip the check under Node.js
```

If [Node.js](https://nodejs.org) is installed, the build also runs the page's own code once and checks
that it composes exactly the notes that Python composes, for every model (step 5 of the build). Without
Node.js the build says so and goes on; the same check then runs in a browser, in `check.html`.

## Looking at it before uploading

Answer **P** at the end of the build (or use `--serve`). The page then opens in the browser at
**http://localhost:8021/bach/**, served from this computer, at the same path as on the site. Its self-check
is at **http://localhost:8021/bach/check.html**. Close the window, or press Ctrl+C, to stop the preview.

Opening `web\dist\bach\index.html` by double-clicking it does not work: browsers do not run JavaScript
modules and WebAssembly from files on the disk, only from a web address.

## Uploading it to amarinescu.ro

The folder `bach` goes into the folder of the website, the one that holds WordPress's files
(`wp-config.php`, `wp-content`, ...). On cPanel hosting such as simplenet.ro's that is usually
`public_html`; when amarinescu.ro is an add-on domain of the account, it is the domain's own folder.

With cPanel's **File Manager**:

1. Open the website's folder (the one with `wp-config.php`).
2. If an older `bach` folder is there, delete it first (see "Updating" below).
3. **Upload** `web\dist\bach.zip` into the folder, then select it and choose **Extract**. This makes the
   folder `bach`. Delete `bach.zip` afterwards.
4. Open **https://amarinescu.ro/bach/** and compose something. Then open
   **https://amarinescu.ro/bach/check.html**: it should end with "Everything works."

With an FTP program (FileZilla, for example), upload the folder `web\dist\bach` itself into the website's
folder instead. Make sure hidden files are uploaded too: the two `.htaccess` files (one in `bach`, one in
`bach\v`) tell the web server the right file types and how long browsers may keep the files. File
Manager shows them after **Settings → Show Hidden Files (dotfiles)**.

WordPress does not get in the way. Its address rules only take over addresses for which no file exists,
so `/bach/` shows this folder rather than a WordPress page. No WordPress plugin is needed, and WordPress's
caching plugins only cache WordPress's own pages.

**The WordPress page "Bach".** The blog already has a page at this address. From the moment the folder is
uploaded, `https://amarinescu.ro/bach/` shows the folder, and the WordPress page can no longer be reached
(it is still there in WordPress's admin). Its contents are part of the new page, so nothing is lost. What
is left to do in WordPress:

- The menu item "Bach" keeps working as it is: it points to the same address.
- Set the old page to **Draft** (Pages → Bach → Quick Edit → Status), so that WordPress's own sitemap and
  search stop listing a page nobody can open. Keep it as a draft rather than deleting it: it is the backup,
  and deleting the folder `bach` from the server brings it back at once.
- **Leave the Media Library alone.** The new page plays and links the files that are already there: the
  film `bach-2.0.mp4`, `bach-2.0.abc`, `bach-2.7.mp3`, `bach-2.7.zip` and `motifs-2.7.txt`, at their
  addresses under `/wp-content/uploads/`. Deleting or replacing them in WordPress breaks them on the page.
- The plugin that drew the sheet music (MusicSheetViewerPlugin) is not used by the new page.

**Updating.** Build again, delete the `bach` folder on the site, and upload the new one. Extracting over
the old folder works too, but leaves the previous version's `v\<fingerprint>` folder behind, unused:
everything the page loads sits in a folder named after a fingerprint of its contents, which is how
visitors' browsers can keep those files for a year and still never use stale ones. The page itself
(`index.html`) is checked for a newer version at every visit.

## Search engines and sharing

The page is built to be found and to look right when shared:

- a title and a description for the search results, a canonical address, and the language of the text;
- real text that search engines can read: what bach21 is, how to use it, how it works, the research behind
  it and the credits, besides the composing tools; one main heading, a clear outline, and a short list of
  contents with links into the page;
- the address keeps what it had: the texts on Bach 2.0 and Bach 2.7 that search engines know from the old
  WordPress page are still at `https://amarinescu.ro/bach/`, under headings with those names;
- structured data (schema.org): the page as a `WebApplication` with its author, part of the website
  amarinescu.ro, and the three papers as `ScholarlyArticle` entries with their DOI or address;
- links back into the website at the foot of the page (`links` in `site.ini`), and links out to the papers,
  the two GitHub projects and the tools the research used;
- Open Graph and Twitter / X cards: a 1200 × 630 picture of the title page (`social.png`), a title and a
  description for Facebook, LinkedIn, WhatsApp, X and others;
- a sitemap (`sitemap.xml`), icons for browser tabs and phones' home screens, and a web app manifest;
- speed and phones, which search engines weigh: the page works on phone screens, its fonts are cut down to
  the letters it uses (about 130 KB), text is sent compressed, and browsers keep the files for a year;
- `check.html` is kept out of search results.

What to do once it is online:

1. **Google Search Console** (https://search.google.com/search-console): add amarinescu.ro as a property
   if it is not there yet. Under **Sitemaps**, submit `https://amarinescu.ro/bach/sitemap.xml`. Then
   paste `https://amarinescu.ro/bach/` into **URL inspection** and choose **Request indexing**.
   WordPress's own sitemap does not know the folder, which is why it gets its own.
2. **Link to it from the blog**: a menu item (Appearance → Menus, a "Custom link" to
   `https://amarinescu.ro/bach/`) and a post that introduces it. Links from the site are how search
   engines find a new page and judge how much it matters.
3. **Bing Webmaster Tools** (https://www.bing.com/webmasters) can import the site from Search Console;
   Bing's index also serves DuckDuckGo and Yahoo.
4. Check what others see: the **Rich Results Test** (https://search.google.com/test/rich-results) for the
   structured data, the **Facebook Sharing Debugger** (https://developers.facebook.com/tools/debug/) for
   the shared picture and text, and **PageSpeed Insights** (https://pagespeed.web.dev) for speed.
5. `author` in `web\site.ini` is set to the name on the papers and in the blog's header. It appears in
   the page's author line, at its foot and in the structured data; change it there if you want another form.

Search engines take from a few days to a few weeks to list a new page and to show changed texts.

## The page's texts and the earlier work

The texts of the page are in `web\src\index.html`: edit them there and build again. The lower part is
plain HTML under the comment "The lower part of the page": the section "About bach21", then "The research
behind bach21" with one entry per generation of the project (a heading with the year and the name, then a
`<div class="entry">` with its text and media), the list of papers, and the credits. Right after it stands
the same list of papers once more as structured data for search engines: change both together.

What became of each part of the old WordPress page:

| On the old page | On the new page |
| --- | --- |
| The texts on Bach 2.0 and Bach 2.7 | Rewritten to read as one story with bach21, with the same facts. "Submitted for review to SoftCOM 2020" became a published paper, and the third paper (ESANN 2025), which is about bach21, joined them |
| The film (`bach-2.0.mp4`) | Played from the Media Library. It is 229 MB, so nothing of it is loaded until Play is pressed; a title card says how long and how large it is (`js\media.js`) |
| The sheet music, drawn by a WordPress plugin from `bach-2.0.abc` | A picture, `web\src\media\bach-2.0-score.svg`, on a sheet of the page's paper, with a link to the ABC file. WordPress shortcodes do not work outside WordPress, and the page's own engraver writes one voice in 4/4, while this piece has chords and is in 6/8. The picture was engraved once with [abcjs](https://www.abcjs.net/) and made small by defining each symbol once (123 KB, 24 KB when sent compressed) |
| The picture of the network's layers (`architecture-2.7.png`) | The same seven layers as a list drawn in the page's style, so it is sharp, readable by search engines, and needs no download |
| The recording (`bach-2.7.mp3`), the database (`bach-2.7.zip`), the motif listing | Played and linked from the Media Library |
| The list of works Bach 2.0 learned from | A list of works with their movements; the BWV numbers of the four violin works were added |
| Links to the conferences' own sites | Replaced by links to the papers themselves: DOI, IEEE Xplore, the ESANN PDF |

When the film or the recording starts, the page's violin stops, and the other way round.

## Settings: site.ini

`web\site.ini` holds what differs from one website to another. Change it, then build again.

| Setting | What it is |
| --- | --- |
| `url` | The page's address, with the slash at the end: the canonical address, the sitemap and the shared links use it |
| `home_url`, `home_name` | The website the page belongs to, linked at the foot of the page and named in the structured data |
| `author` | Your name, for the author line at the foot of the page and the structured data; empty leaves it out |
| `links` | Other pages of the website, linked at the foot of the page: one per line as `Name \| address`, each line indented; empty for none |
| `language`, `locale` | The language of the page's texts (they are in English) and the locale for social networks |
| `title` | The title in the browser's tab and in search results; best under 60 characters |
| `social_title` | The title when the page is shared; empty means the same as `title` |
| `description` | The text under the title in search results and when shared; best 120 to 160 characters |
| `index` | `yes`: search engines may list the page; `no`: they are asked not to, for example while trying it out |

The page's texts themselves are in `web\src\index.html` (see the section above).

## What is in the folder

| File | What it is |
| --- | --- |
| `index.html` | The page |
| `check.html` | The self-check: open it after uploading; not listed by search engines |
| `.htaccess` | Settings for the web server: file types, compression, caching (each only where the server supports it) |
| `sitemap.xml`, `manifest.webmanifest` | The sitemap for search engines; the description of the page as an app for phones |
| `favicon.ico`, `icon.svg`, `apple-touch-icon.png`, `icon-192.png`, `icon-512.png` | Icons for tabs, bookmarks and home screens |
| `social.png` | The picture shown when the page is shared |
| `v\<fingerprint>\js\` | The page's code (see [Files](#files)) and `glyphs.js`, the outlines of the music symbols |
| `v\<fingerprint>\models\` | Per model: the network (`.bin`) and its notes with 300 phrases of real music for "Inspire me" (`.json`) |
| `v\<fingerprint>\fonts\` | EB Garamond and UnifrakturMaguntia, cut down to the letters the page uses, with their licences |
| `v\<fingerprint>\media\` | Pictures the page's texts show: the sheet music of Bach 2.0 |
| `v\<fingerprint>\kernel.wasm` | The WebAssembly kernel (266 bytes, see `web\kernel.py`) |
| `v\<fingerprint>\check.json` | What Python computed at build time, for the self-check |

## How it works

- **The network** is the NumPy engine of the single-file program (`gui\engine.py`), written in JavaScript
  (`js\engine.js`). The build converts each model's engine file into a small binary file. Almost all the
  work of a note is one operation, the LSTM's matrix times its state, 128 times per note; that runs in a
  WebAssembly function that multiplies four numbers at a time (`web\kernel.py` writes its bytes). A note
  takes about 6 ms on a desktop computer, so 1000 notes take a few seconds. Composing runs in a background
  thread (a Web Worker), so the page stays responsive and the score grows as the notes arrive.
- **The same piece as the GUI.** The page draws its random numbers with the same generator as NumPy
  (Mersenne Twister, seeded with the variation), samples with a port of `sampling.py` that even adds
  numbers in NumPy's order, and computes the network's scores to within about a hundred-thousandth of
  NumPy's (float32 rounding, added up in another order). So it writes the GUI's notes. In theory a draw
  that lands almost exactly on the boundary between two notes could go the other way; the self-check
  composes 200 notes per model and reports it if that ever happens.
- **The score** is engraved by a port of `gui\engraving.py` and drawn as SVG, with the outlines of the
  Bravura music font taken out of the font at build time, so it looks like the GUI's score.
- **The sound** is a port of the GUI's violin synthesizer (`gui\synth.py`) to Web Audio, with the same
  reverberation and limiter.
- **The files** are written in the browser with the GUI's names and contents. A JSON record saved on the
  page can be opened in the GUI (**Open…**, for its seed phrase), and the other way round.
- The page remembers its settings and the seed phrase in the browser (local storage), not on the server.

## Browsers

Current versions of Chrome, Edge, Firefox and Safari, on computers and phones. The page needs JavaScript
modules, Web Workers, WebAssembly and Web Audio, which all of them have had for years. On a browser
without WebAssembly's SIMD instructions it composes in plain JavaScript, about four times slower, and says
so in the line of facts at the top of the page. Phones compose more slowly than computers, and on a narrow screen the staff and
the keyboard scroll sideways. On a touch screen a tap writes or selects a note (a swipe scrolls), and
buttons for the selected note appear under the staff, in place of the arrow keys and the right mouse button.

## Tests

```bat
python -m unittest discover -s web/tests -t .
```

(from the project folder, in the project's environment). They compare the page's JavaScript with the
Python it was ported from, on cases made in Python: the random numbers, sums and drawn notes bit for bit,
the network's scores and whole pieces for untrained networks with every option of the network, the
engraving of 48 pieces (and of pieces growing note by note), the MIDI and MusicXML files note for note, the
JSON record and the reading of seed files. They also check the kernel, the model files and the settings, and
build the whole page into a temporary folder to check its texts for search engines, its pictures, its links
into the page, the outline of the research section and the papers' structured data.
Most of them need Node.js and are skipped without it; the page build is skipped while there is no trained
model.

## Files

| File | What it does |
| --- | --- |
| `step 6 - build_web.bat` | Builds the page (see above) |
| `build_web.py` | The build: models, kernel, music symbols, fonts, pictures, the page, the check, the zip, the preview |
| `kernel.py` | Writes the WebAssembly kernel, byte by byte, from its instructions |
| `site.ini` | The address, the texts for search engines and the other settings of the website |
| `build_requirements.txt` | fontTools and Brotli, installed by step 6 |
| `src\index.html`, `src\check.html` | The page and the self-check page, as templates the build fills in |
| `src\style.css` | The look: the GUI's colours, paper and type, for wide and narrow screens and for printing |
| `src\js\main.js` | Ties the page together: models, settings, composing, playback, files |
| `src\js\media.js` | The title card over the film in the lower part of the page |
| `src\media\` | Pictures of the page's texts (the sheet music of Bach 2.0); the build copies them next to the code |
| `src\js\seed.js` | The seed phrase editor: staff, note values, piano keyboard, editing, undo |
| `src\js\score.js`, `titlepage.js`, `render.js` | The composition's score, the title page with B-A-C-H, and the drawing of engraved music as SVG |
| `src\js\engraving.js`, `vocab.js` | Ports of `gui\engraving.py` and `gui\vocab.py` |
| `src\js\engine.js`, `compose.js`, `worker.js` | The network, the composing loop, and the background thread that runs them |
| `src\js\random.js`, `sampling.js` | NumPy's random generator and a port of `sampling.py` |
| `src\js\synth.js` | The violin sound and playback |
| `src\js\files.js` | MIDI, MusicXML and JSON files, and reading seed files |
| `src\js\check.js` | The self-check, used by `check.html`, by the build and by the tests |
| `tests\` | `test_web.py` (see [Tests](#tests)) and `run_checks.mjs`, which runs the self-check under Node.js |

The build's temporary files go to `web\build\`, its result to `web\dist\`; git ignores both.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| "There is no trained model to put on the page" | Train first: `step 2 - train_bach_violin.bat`. |
| Installing fontTools or Brotli fails | Check the internet connection and run step 6 again. |
| "The page's self-check failed under Node.js" | The page would not compose what the GUI composes. The messages above say where; please report them. `--no-check` builds anyway. |
| "The preview could not start on port 8021" | Another preview is still open. Close its window and try again. |
| The page says it "could not load its code", or stays at "Loading…" | Open `check.html` on the site: it names the file that could not be loaded. Usually a file is missing: upload the whole folder again, hidden `.htaccess` files included. |
| https://amarinescu.ro/bach/ shows WordPress's "page not found" | The folder is not where WordPress's files are, or it has another name. It must be `bach`, next to `wp-config.php`. |
| An old version still shows after an update | Reload the page (Ctrl+F5). |
| No sound | Browsers play sound only after a click or a tap on the page; press Play again. Check the volume slider. On an iPhone, the silent switch also silences web pages. |
| The film or the recording of the earlier networks does not play | They are the files of WordPress's Media Library (`/wp-content/uploads/2019/...`). Check that they are still there. In the preview on this computer they are fetched from the live site, so they need the internet. |
| The film takes long to start, or stutters | It is 229 MB for 89 seconds, about 20 Mbit/s. Converted to a few megabits per second (H.264, for example with HandBrake) it starts at once on any connection. Put the smaller file in the place of the old one under the same name, with the hosting's File Manager or FTP: then the page needs no change. |
| Search results show the old title or description | Search engines update in days to weeks. Request indexing again in Search Console to speed it up. |
