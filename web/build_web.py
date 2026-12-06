"""Builds the bach21 web page: web/dist/bach, ready to upload. "step 6 - build_web.bat" runs this.

    python web/build_web.py [--serve] [--no-check]      (in the project's environment)

The page is the GUI as a web page: write a seed phrase, let the model continue it, see it engraved, hear
it, save it. It needs no server of its own: everything runs in the visitor's browser, so it can live in
any folder of an ordinary web space, such as the "bach" folder of a WordPress site on shared hosting.
The address it is built for, its texts for search engines and a few other things are set in
web/site.ini.

What the build does, in order:

1. The models. Every trained model the GUI lists is checked and written once more as an engine file,
   exactly as for the single-file program (gui/build_exe.stage_models: the scores of the NumPy engine
   must agree with PyTorch's, and it must compose the same pieces). Each is then converted into a model
   file for the page (write_model_file), and its vocabulary and a few hundred phrases of real music for
   "Inspire me" go into a small JSON file next to it.
2. The pieces of the page: the WebAssembly kernel (web/kernel.py), the outlines of the music symbols
   from the Bravura font (the page needs no music font), the text fonts, reduced to the letters the
   page uses and compressed as WOFF2, and the pictures of the page's texts (web/src/media).
3. The pictures: the icons (favicon, home screen) and the picture shown when the page is shared.
4. The page: index.html filled in with the address, the texts for search engines and social networks
   and the structured data, the check page, the server settings (.htaccess), a sitemap and the web
   app manifest. Everything the page loads goes into a folder named after a fingerprint of its
   contents (v/<fingerprint>), so browsers can keep it for a year and still never see stale files.
5. The check (when Node.js is installed): the page's own code runs its self-check (js/check.js) and
   must compute what Python computed in step 1. Without Node, open check.html in the preview or after
   uploading.
6. web/dist/bach.zip, the folder in one file, for uploading through the hosting's file manager.

With --serve it then serves the page on this computer, at the same path it will have on the site
(http://localhost:8021/bach/), and opens it in the browser. Everything temporary goes to web/build.
"""
import argparse
import configparser
import datetime
import hashlib
import html
import http.server
import json
import os
import random
import shutil
import socketserver
import struct
import subprocess
import sys
import threading
import webbrowser
import zipfile

WEB = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(WEB)
# The project's modules (config.py, gui, ...) are imported from the project folder; this folder itself
# must not be on the import path, where its modules would shadow others.
sys.path[:] = [path for path in sys.path if os.path.abspath(path or os.curdir) != WEB]
sys.path.insert(0, PROJECT)
sys.path.insert(1, WEB)

import numpy as np  # noqa: E402

SOURCE = os.path.join(WEB, 'src')
BUILD = os.path.join(WEB, 'build')
DIST = os.path.join(WEB, 'dist')
FOLDER_NAME = 'bach'                 # the folder the page lives in, on the site and in web/dist
SITE_FILE = os.path.join(WEB, 'site.ini')
PREVIEW_PORT = 8021

MODEL_FORMAT = 1                     # of the web model files; js/engine.js reads this format
MODEL_MAGIC = b'B21WEB1\0'
ALIGN = 16                           # bytes; arrays in a model file start at multiples of it
PHRASES = 300                        # phrases of real music per model, for "Inspire me"
CHECK_LAYOUT_WIDTH = 150.0           # staff spaces: the width check.js engraves the check piece at

# Characters the text fonts keep: Latin with Western and Central European letters (Romanian included),
# punctuation, arrows used in hints, and the music signs ♩ ♭ ♮ ♯.
TEXT_UNICODES = ('U+0020-007E,U+00A0-017F,U+0218-021B,U+02C6,U+02DA,U+02DC,U+2010-2027,U+2030-203A,'
                 'U+2044,U+20AC,U+2122,U+2190-2195,U+2212,U+2669,U+266D-266F')
# The Fraktur font is only used for names: "bach21" and, for the earlier networks, "Bach 2.0" and "Bach 2.7".
# Its file holds just these characters; a name with other letters needs them added here.
FRAKTUR_TEXT = 'bach21B .07'
TEXT_FEATURES = ['kern', 'liga', 'clig', 'calt', 'onum', 'lnum', 'tnum', 'pnum', 'ccmp', 'locl', 'mark', 'mkmk']


class BuildError(Exception):
    """The build cannot go on; the message says why, in words meant for the person at the keyboard."""


def say(text: str = ''):
    print(text, flush=True)


# ----- settings of the site


def read_site() -> dict:
    """The settings in web/site.ini, with defaults for anything left out."""
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(SITE_FILE, encoding='utf-8')
    section = parser['site'] if parser.has_section('site') else {}
    site = {
        'url': section.get('url', 'https://amarinescu.ro/bach/').strip(),
        'home_url': section.get('home_url', 'https://amarinescu.ro/').strip(),
        'home_name': section.get('home_name', 'amarinescu.ro').strip(),
        'author': section.get('author', '').strip(),
        'language': section.get('language', 'en').strip(),
        'locale': section.get('locale', 'en_US').strip(),
        'title': section.get('title', 'bach21: compose new music in the style of J. S. Bach').strip(),
        'social_title': section.get('social_title', '').strip(),
        'description': section.get('description', '').strip(),
        'index': section.get('index', 'yes').strip().lower() not in ('no', 'false', '0'),
        'links': read_links(section.get('links', '')),
    }
    if not site['url'].startswith(('http://', 'https://')):
        raise BuildError(f'The address in web/site.ini must start with https:// (it is "{site["url"]}").')
    if not site['url'].endswith('/'):
        site['url'] += '/'
    if not site['description']:
        site['description'] = ('Write a few notes and a neural network trained on Bach\'s violin music continues them: '
                               'new music, engraved as sheet music, played in your browser, and saved as MIDI and MusicXML.')
    site['social_title'] = site['social_title'] or site['title']
    return site


def read_links(text: str) -> list[tuple[str, str]]:
    """The "links" setting of web/site.ini: one link per line, as "Name | address". Returns (name, address)
    pairs; a line that is not of that form, or whose address is not a web address, stops the build."""
    links = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        name, separator, address = (part.strip() for part in line.partition('|'))
        if not separator or not name or not address.startswith(('http://', 'https://')):
            raise BuildError(f'A line of "links" in web/site.ini is not of the form "Name | https://...": {line}')
        links.append((name, address))
    return links


# ----- 1. the models


def write_model_file(engine_path: str, path: str) -> dict:
    """Writes a model for the page from an engine file of gui/engine.py (export_engine).

    The file is MODEL_MAGIC, the length of a JSON header (4 bytes, little-endian), the header, then every
    array at a multiple of 16 bytes: float32 for weights, int32 for look-up tables, little-endian. The
    header holds the engine's settings ('meta') and, per array, its offset, length, type and shape.
    The vocabulary is not in it: the page gets the words with the phrases (see the model's JSON file).
    Returns the header.
    """
    with np.load(engine_path, allow_pickle=False) as file:
        meta = json.loads(str(file['meta']))
        arrays = {name: file[name] for name in file.files if name not in ('meta', 'words')}
    converted = {}
    for name, array in arrays.items():
        if array.dtype.kind == 'f':
            converted[name] = np.ascontiguousarray(array, dtype='<f4')
        elif array.dtype.kind in 'iu':
            if array.size and (array.min() < -2**31 or array.max() >= 2**31):
                raise BuildError(f'The array {name} does not fit 32-bit integers.')
            converted[name] = np.ascontiguousarray(array, dtype='<i4')
        else:
            raise BuildError(f'The array {name} has a type the page cannot read ({array.dtype}).')

    def header_for(start: int) -> dict:
        entries, offset = {}, start
        for name, array in converted.items():
            entries[name] = {'offset': offset, 'length': int(array.size), 'shape': list(array.shape),
                             'dtype': 'float32' if array.dtype.kind == 'f' else 'int32'}
            offset += -(-array.nbytes // ALIGN) * ALIGN
        return {'format': MODEL_FORMAT, 'meta': meta, 'arrays': entries}

    # The arrays' offsets depend on the header's length, which depends on the offsets: settle it in rounds.
    start = 0
    for _ in range(4):
        text = json.dumps(header_for(start), separators=(',', ':')).encode('utf-8')
        new_start = -(-(len(MODEL_MAGIC) + 4 + len(text)) // ALIGN) * ALIGN
        if new_start == start:
            break
        start = new_start
    header = header_for(start)
    text = json.dumps(header, separators=(',', ':')).encode('utf-8')
    with open(path, 'wb') as out:
        out.write(MODEL_MAGIC + struct.pack('<I', len(text)) + text)
        for name, array in converted.items():
            out.write(b'\0' * (header['arrays'][name]['offset'] - out.tell()))
            out.write(array.tobytes())
    return header


def model_slug(model) -> str:
    """bach-violin, bach-violin-plain: the model's file names on the page."""
    return f'{model.composer}-{model.folder}' + (f'-{model.variant}' if model.variant else '')


def subtitle_of(model) -> str:
    """The instrument line of the title page, as the GUI words it (main_window._subtitle)."""
    from gui.main_window import MainWindow
    return MainWindow._subtitle(model)


def layout_figures(tokens: list[str], width: float) -> dict:
    """What check.js compares of the engraving: lines, symbols and the sum of their x positions."""
    from gui.engraving import layout
    from gui.vocab import decode
    page = layout([decode(token) for token in tokens], width)
    return {'width': width, 'systems': len(page.systems),
            'glyphs': sum(len(system.glyphs) for system in page.systems),
            'x_sum': float(sum(glyph.x for system in page.systems for glyph in system.glyphs))}


def stage_models(assets: str) -> tuple[list, list]:
    """Step 1: checks and converts every model. Returns the page's list of models and the check data."""
    from gui import build_exe, engine
    from gui.models import COMPOSERS, ModelFile, find_models, load_model
    bundle = os.path.join(BUILD, 'bundle')
    try:
        expectations = build_exe.stage_models(bundle=bundle)
    except build_exe.BuildError as error:
        raise BuildError(str(error)) from error
    os.makedirs(os.path.join(assets, 'models'), exist_ok=True)
    catalog, checks = [], []
    for model in find_models():
        expected = expectations['models'][model.key]
        stem = os.path.splitext(os.path.basename(model.path))[0]
        staged = ModelFile(model.composer, model.folder, model.variant,
                           os.path.join(bundle, 'bach21data', model.composer, model.folder, stem + engine.EXTENSION))
        loaded = load_model(staged)                         # the engine file, as the program would use it
        slug = model_slug(model)
        binary = os.path.join(assets, 'models', slug + '.bin')
        write_model_file(staged.path, binary)
        # The vocabulary, the first phrase (the GUI's first seed phrase) and phrases for "Inspire me".
        rng = random.Random(1)
        phrases, seen = [], set()
        for _ in range(PHRASES * 3):
            phrase = loaded.corpus_phrase(16, rng)
            if phrase and tuple(phrase) not in seen:
                seen.add(tuple(phrase))
                phrases.append(phrase)
            if len(phrases) >= PHRASES:
                break
        first = loaded.corpus_phrase(16, random.Random(21), flowing=True) or (phrases[0] if phrases else [])
        data = {'words': loaded.vocabulary.words, 'first': first, 'phrases': phrases}
        with open(os.path.join(assets, 'models', slug + '.json'), 'wt', encoding='utf-8') as file:
            json.dump(data, file, separators=(',', ':'))
        composer_name = COMPOSERS.get(model.composer.lower(), model.composer.capitalize())
        catalog.append({
            'key': model.key, 'label': model.label, 'composer': model.composer, 'folder': model.folder,
            'variant': model.variant, 'composerName': composer_name, 'subtitle': subtitle_of(model),
            'credit': f'bach21, after {composer_name}',
            'file': f'models/{slug}.bin', 'data': f'models/{slug}.json', 'bytes': os.path.getsize(binary),
            'weights': loaded.weights, 'context': loaded.context, 'heldOutLoss': loaded.held_out_loss,
            # What the JSON record of a composition names as its model, as the GUI does.
            'record': f'bach21data/{model.composer}/{model.folder}/{stem}.torch',
        })
        checks.append({
            'label': model.label, 'file': f'models/{slug}.bin', 'data': f'models/{slug}.json',
            'bytes': os.path.getsize(binary), 'seed': expected['seed'], 'generated': expected['generated'],
            'variation': expected['variation'], 'temperature': expected['temperature'],
            'rhythm_temperature': expected['rhythm_temperature'], 'checkpoints': expected['checkpoints'],
            'layout': layout_figures(expected['seed'] + expected['generated'], CHECK_LAYOUT_WIDTH),
        })
        say(f'  {model.label}: {os.path.getsize(binary) / 1e6:.1f} MB, {len(phrases)} phrases for "Inspire me"')
    return catalog, checks


# ----- 2. the pieces of the page


def glyph_outlines() -> dict:
    """The outlines of the music symbols the page draws, from the Bravura font, as SVG path data.

    Coordinates are staff spaces with y pointing down and the glyph's origin at (0, 0): the units of the
    engraving (Bravura's em is four staff spaces). Three decimals: a thousandth of a staff space.
    """
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont
    from gui.engraving import GLYPHS
    outlines = {}
    with TTFont(os.path.join(PROJECT, 'gui', 'fonts', 'Bravura.otf')) as font:     # closed when done
        scale = 4.0 / font['head'].unitsPerEm
        cmap = font.getBestCmap()
        glyph_set = font.getGlyphSet()
        for name, character in GLYPHS.items():
            pen = SVGPathPen(glyph_set, ntos=lambda value: f'{value:.3f}'.rstrip('0').rstrip('.') or '0')
            glyph_set[cmap[ord(character)]].draw(TransformPen(pen, (scale, 0, 0, -scale, 0, 0)))
            outlines[name] = pen.getCommands()
    return outlines


def write_glyphs(path: str, outlines: dict):
    """js/glyphs.js: the outlines as a JavaScript module (render.js imports it)."""
    with open(path, 'wt', encoding='utf-8', newline='\n') as file:
        file.write('// The outlines of the music symbols, from the Bravura music font (SIL Open Font License),\n'
                   '// in staff spaces with y down. Written by web/build_web.py; do not edit.\n')
        file.write('export const GLYPHS = ' + json.dumps(outlines, indent=0) + ';\n')


def subset_font(source: str, target: str, unicodes: str = TEXT_UNICODES, text: str = ''):
    """A WOFF2 copy of a font with only the given characters (and all its weights, for a variable font)."""
    try:
        from fontTools import subset
        import brotli  # noqa: F401  (WOFF2 needs it)
    except ImportError as error:
        raise BuildError('fontTools and brotli are missing from the environment. Start the build with '
                         '"step 6 - build_web.bat", which installs them.') from error
    import logging
    logging.getLogger('fontTools').setLevel(logging.ERROR)   # not the notes about tables it leaves out
    options = subset.Options()
    options.flavor = 'woff2'
    options.layout_features = TEXT_FEATURES
    options.name_IDs = ['*']                     # keep the font's names and its licence notice
    options.notdef_outline = True
    options.hinting = False                      # browsers do not need TrueType hinting on today's screens
    font = subset.load_font(source, options)
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=subset.parse_unicodes(unicodes) if unicodes else [], text=text)
    subsetter.subset(font)
    subset.save_font(font, target, options)
    font.close()                                 # the source file stays open until then


def write_fonts(folder: str):
    fonts = os.path.join(PROJECT, 'gui', 'fonts')
    os.makedirs(folder, exist_ok=True)
    subset_font(os.path.join(fonts, 'EBGaramond.ttf'), os.path.join(folder, 'EBGaramond.woff2'))
    subset_font(os.path.join(fonts, 'EBGaramond-Italic.ttf'), os.path.join(folder, 'EBGaramond-Italic.woff2'))
    subset_font(os.path.join(fonts, 'UnifrakturMaguntia-Book.ttf'), os.path.join(folder, 'UnifrakturMaguntia.woff2'),
                unicodes='', text=FRAKTUR_TEXT)
    for name in ('OFL-EBGaramond.txt', 'OFL-UnifrakturMaguntia.txt', 'OFL-Bravura.txt'):
        shutil.copyfile(os.path.join(fonts, name), os.path.join(folder, name))


# ----- 3. the pictures


def icon_image(font, size: int, rounded: bool):
    """The program's icon (theme.app_icon) at any size: a treble clef in gilt on a walnut tile. Without
    rounded corners for phones, which round them themselves."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QImage, QPainter
    from gui import theme
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(theme.WALNUT_RAISED))
    radius = size * 0.2 if rounded else 0
    painter.drawRoundedRect(0, 0, size, size, radius, radius)
    scale = size / 8.6                    # the clef is about 7 staff spaces high
    painter.translate(size / 2 - 1.34 * scale, size / 2 + 0.85 * scale)
    painter.scale(scale, scale)
    painter.setBrush(QColor(theme.GILT))
    painter.drawPath(font.path('gClef'))
    painter.end()
    return image


def write_favicon(icon, path: str):
    """Writes a QIcon as a small favicon.ico: 16, 32 and 48 pixels, each stored as a PNG.

    The desktop program's .ico (build_exe.write_icon) carries seven sizes up to 256 pixels in the classic
    uncompressed form Windows Explorer likes, over 100 KB; a browser tab only ever shows 16 to 48 pixels,
    and every browser in use reads PNG pictures inside an .ico, so this one is a few kilobytes.
    """
    from PySide6.QtCore import QBuffer, QIODevice, QSize
    from PySide6.QtGui import QImage
    pictures = []
    for size in (16, 32, 48):
        image = icon.pixmap(QSize(size, size), 1.0).toImage().convertToFormat(QImage.Format.Format_ARGB32)
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if not image.save(buffer, 'PNG'):
            raise BuildError(f'The {size}-pixel favicon could not be drawn.')
        pictures.append((size, bytes(buffer.data())))
    offset = 6 + 16 * len(pictures)                                       # after the directory
    with open(path, 'wb') as file:
        file.write(struct.pack('<HHH', 0, 1, len(pictures)))             # reserved, 1 = icon, number of pictures
        for size, data in pictures:
            # width, height, colours (0: no palette), reserved, planes, bits per pixel, size, offset
            file.write(struct.pack('<BBBBHHII', size, size, 0, 0, 1, 32, len(data), offset))
            offset += len(data)
        for _, data in pictures:
            file.write(data)


def draw_pictures(target: str, glyphs: dict):
    """The icons and the picture shown when the page is shared, drawn with the GUI's own code (Qt)."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtWidgets import QApplication
    from gui import theme
    from gui.render import MusicFont
    from gui.splash import HEIGHT, WIDTH, Splash
    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme.load_fonts()
    font = MusicFont()
    write_favicon(theme.app_icon(font), os.path.join(target, 'favicon.ico'))
    for size, name, rounded in ((180, 'apple-touch-icon.png', False), (192, 'icon-192.png', True),
                                (512, 'icon-512.png', True)):
        if not icon_image(font, size, rounded).save(os.path.join(target, name), 'PNG'):
            raise BuildError(f'The icon {name} could not be written.')
    # A scalable icon for browsers that take one: the treble clef in gilt on a walnut tile, as app_icon.
    with open(os.path.join(target, 'icon.svg'), 'wt', encoding='utf-8') as file:
        file.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 86 86"><rect width="86" height="86" rx="17" '
                   f'fill="{theme.WALNUT_RAISED}"/><path transform="translate(29.6 51.5) scale(10)" fill="{theme.GILT}" '
                   f'd="{glyphs["gClef"]}"/></svg>\n')
    # The picture for social networks (1200 x 630): the title page on the desk, every note of the motif inked.
    picture = QImage(1200, 630, QImage.Format.Format_RGB32)
    picture.fill(QColor(theme.WALNUT))
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    scale = 560 / HEIGHT
    painter.translate((1200 - WIDTH * scale) / 2, (630 - HEIGHT * scale) / 2)
    painter.scale(scale, scale)
    theme.paint_paper(painter, QRectF(0, 0, WIDTH, HEIGHT), shadow=True)
    splash = Splash(font)
    splash.inked = 4
    splash.status = ''
    splash.drawContents(painter)
    painter.end()
    if not picture.save(os.path.join(target, 'social.png'), 'PNG'):
        raise BuildError('The picture for social networks could not be written.')
    del app                                              # Qt is done; the build carries on without it


# ----- 4. the page


def fingerprint(folder: str) -> str:
    """A short fingerprint of every file in a folder: it changes whenever any of them changes."""
    digest = hashlib.sha256()
    for directory, _, names in sorted(os.walk(folder)):
        for name in sorted(names):
            path = os.path.join(directory, name)
            digest.update(os.path.relpath(path, folder).replace(os.sep, '/').encode('utf-8'))
            with open(path, 'rb') as file:
                digest.update(file.read())
    return digest.hexdigest()[:10]


def json_for_html(value) -> str:
    """JSON inside a <script> element: '</' could end the element early, so it is written '<\\/'."""
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')


def fill(template: str, values: dict) -> str:
    for name, value in values.items():
        template = template.replace('{{' + name + '}}', value)
    if '{{' in template:
        start = template.index('{{')
        raise BuildError(f'The page template has a placeholder the build does not know: {template[start:start + 30]}')
    return template


def training_text(catalog: list) -> str:
    """How the About section describes what the default model learned from."""
    first = catalog[0]
    if first['folder'] == 'all':
        return f'the music of {first["composerName"]} in the corpus of music21, a toolkit for computational musicology'
    return (f'{first["composerName"]}\'s music for {first["folder"]}: every {first["folder"]} part of his in the corpus '
            f'of music21, a toolkit for computational musicology')


def write_page(target: str, assets_name: str, site: dict, catalog: list):
    """index.html, check.html, .htaccess, the sitemap and the manifest."""
    e = html.escape
    url = site['url']
    social_image = url + 'social.png'
    json_ld = {
        '@context': 'https://schema.org', '@type': 'WebApplication', 'name': 'bach21', 'url': url,
        'description': site['description'], 'image': social_image, 'inLanguage': site['language'],
        'applicationCategory': 'MultimediaApplication', 'operatingSystem': 'Any',
        'browserRequirements': 'Requires JavaScript, WebAssembly and the Web Audio API',
        'isAccessibleForFree': True, 'offers': {'@type': 'Offer', 'price': '0', 'priceCurrency': 'EUR'},
        'isPartOf': {'@type': 'WebSite', 'name': site['home_name'], 'url': site['home_url']},
    }
    if site['author']:
        json_ld['author'] = {'@type': 'Person', 'name': site['author'], 'url': site['home_url']}
    footer = f'bach21 is part of <a href="{e(site["home_url"])}">{e(site["home_name"])}</a>.'
    if site['author']:
        footer = f'bach21 by {e(site["author"])}, part of <a href="{e(site["home_url"])}">{e(site["home_name"])}</a>.'
    # The other pages of the website: links back into it, for visitors and for search engines.
    footer_links = ''
    if site['links']:
        items = ''.join(f'<a href="{e(address)}">{e(name)}</a>' for name, address in site['links'])
        footer_links = f'<nav class="foot-links" aria-label="{e(site["home_name"])}">{items}</nav>'
    values = {
        'LANG': e(site['language']), 'TITLE': e(site['title']), 'DESCRIPTION': e(site['description']),
        'CANONICAL': e(url), 'SITE_NAME': e(site['home_name']), 'SOCIAL_TITLE': e(site['social_title']),
        'SOCIAL_IMAGE': e(social_image), 'LOCALE': e(site['locale']),
        'SOCIAL_IMAGE_ALT': 'The title page of bach21, with the notes B flat, A, C and B: Bach\'s name in music',
        'ROBOTS': '' if site['index'] else '<meta name="robots" content="noindex">',
        'AUTHOR_META': f'<meta name="author" content="{e(site["author"])}">' if site['author'] else '',
        'ASSETS': f'v/{assets_name}/', 'JSON_LD': json_for_html(json_ld),
        'SITE_DATA': json_for_html({'models': catalog, 'url': url}),
        'TRAINING_TEXT': e(training_text(catalog)), 'FOOTER': footer, 'FOOTER_LINKS': footer_links,
    }
    with open(os.path.join(SOURCE, 'index.html'), 'rt', encoding='utf-8') as file:
        page = fill(file.read(), values)
    with open(os.path.join(target, 'index.html'), 'wt', encoding='utf-8', newline='\n') as file:
        file.write(page)
    with open(os.path.join(SOURCE, 'check.html'), 'rt', encoding='utf-8') as file:
        check = fill(file.read(), {'ASSETS': f'v/{assets_name}/'})
    with open(os.path.join(target, 'check.html'), 'wt', encoding='utf-8', newline='\n') as file:
        file.write(check)

    today = datetime.date.today().isoformat()
    with open(os.path.join(target, 'sitemap.xml'), 'wt', encoding='utf-8', newline='\n') as file:
        file.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                   '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                   f'  <url><loc>{e(url)}</loc><lastmod>{today}</lastmod></url>\n'
                   '</urlset>\n')
    manifest = {
        'name': 'bach21', 'short_name': 'bach21', 'description': site['description'], 'start_url': './',
        'scope': './', 'display': 'standalone', 'background_color': '#221a14', 'theme_color': '#221a14',
        'lang': site['language'],
        'icons': [{'src': 'icon-192.png', 'sizes': '192x192', 'type': 'image/png'},
                  {'src': 'icon-512.png', 'sizes': '512x512', 'type': 'image/png'},
                  {'src': 'icon.svg', 'sizes': 'any', 'type': 'image/svg+xml'}],
    }
    with open(os.path.join(target, 'manifest.webmanifest'), 'wt', encoding='utf-8', newline='\n') as file:
        json.dump(manifest, file, indent=1, ensure_ascii=False)
    write_server_settings(target)


HTACCESS = """\
# Settings for the web server (Apache or LiteSpeed, as on shared hosting such as simplenet.ro), written
# by web/build_web.py. Each block only takes effect if the server has the module it needs, so none of it
# can break the site. WordPress's own rules in the folder above do not get in the way: they only take
# over addresses where no file exists.

DirectoryIndex index.html

# The right types, so that browsers accept the files: JavaScript modules, the WebAssembly kernel, fonts.
<IfModule mod_mime.c>
  AddType text/javascript .js
  AddType application/wasm .wasm
  AddType font/woff2 .woff2
  AddType application/manifest+json .webmanifest
  AddType application/octet-stream .bin
  AddType image/svg+xml .svg
  AddCharset utf-8 .html .css .js .json .webmanifest .xml .svg
</IfModule>

# Text is sent compressed. (The model files are left alone: their numbers hardly compress.)
<IfModule mod_deflate.c>
  AddOutputFilterByType DEFLATE text/html text/css text/javascript application/javascript application/json application/manifest+json image/svg+xml application/xml text/xml
</IfModule>

<IfModule mod_headers.c>
  Header always set X-Content-Type-Options "nosniff"
  Header always set Referrer-Policy "strict-origin-when-cross-origin"
  # The page itself is checked for a newer version at every visit (the files it loads are versioned,
  # see v/.htaccess); the check page stays out of search engines.
  <FilesMatch "\\.(html|webmanifest|xml)$">
    Header set Cache-Control "no-cache"
  </FilesMatch>
  <FilesMatch "^check\\.html$">
    Header set X-Robots-Tag "noindex, nofollow"
  </FilesMatch>
</IfModule>
"""

HTACCESS_VERSIONED = """\
# Everything below this folder is versioned: a new build puts it into a folder with a new name. So
# browsers may keep these files for a year without asking again. Written by web/build_web.py.
<IfModule mod_headers.c>
  Header set Cache-Control "public, max-age=31536000, immutable"
</IfModule>
"""


def write_server_settings(target: str):
    with open(os.path.join(target, '.htaccess'), 'wt', encoding='utf-8', newline='\n') as file:
        file.write(HTACCESS)
    with open(os.path.join(target, 'v', '.htaccess'), 'wt', encoding='utf-8', newline='\n') as file:
        file.write(HTACCESS_VERSIONED)


# ----- 5. the check, 6. the zip


def node_check(assets: str) -> bool:
    """Runs the page's self-check under Node.js, if it is installed. Returns whether it ran."""
    node = shutil.which('node')
    if node is None:
        return False
    runner = os.path.join(WEB, 'tests', 'run_checks.mjs')
    result = subprocess.run([node, runner, assets], capture_output=True, text=True, encoding='utf-8', errors='replace')
    for line in result.stdout.rstrip().splitlines():
        say('    ' + line)
    if result.returncode != 0:
        raise BuildError('The page\'s self-check failed under Node.js (see above).'
                         + (f'\n{result.stderr.strip()[-1500:]}' if result.stderr.strip() else ''))
    return True


def write_zip(folder: str, path: str):
    """The page's folder as one zip file, with the folder itself at the top (bach/index.html, ...)."""
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for directory, _, names in sorted(os.walk(folder)):
            for name in sorted(names):
                full = os.path.join(directory, name)
                inside = os.path.join(FOLDER_NAME, os.path.relpath(full, folder)).replace(os.sep, '/')
                archive.write(full, inside)


def folder_size(folder: str) -> int:
    return sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(folder) for n in names)


# ----- the preview


class PreviewHandler(http.server.SimpleHTTPRequestHandler):
    """Serves web/dist at http://localhost:8021/ with the types the page needs. (Python on Windows takes
    file types from the registry, where .js is sometimes "text/plain", which browsers refuse for modules.)"""
    extensions_map = {
        '': 'application/octet-stream', '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
        '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.json': 'application/json',
        '.wasm': 'application/wasm', '.woff2': 'font/woff2', '.svg': 'image/svg+xml', '.png': 'image/png',
        '.ico': 'image/x-icon', '.xml': 'application/xml', '.webmanifest': 'application/manifest+json',
        '.bin': 'application/octet-stream', '.txt': 'text/plain; charset=utf-8',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIST, **kwargs)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, format, *args):        # quiet: one line per page, not per file
        if self.path.endswith(('/', '.html')):
            say(f'  {self.command} {self.path}')


def serve(open_browser: bool = True):
    address = f'http://localhost:{PREVIEW_PORT}/{FOLDER_NAME}/'
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    try:
        server = socketserver.ThreadingTCPServer(('127.0.0.1', PREVIEW_PORT), PreviewHandler)
    except OSError as error:
        raise BuildError(f'The preview could not start on port {PREVIEW_PORT} ({error}). Is another preview still open?')
    say()
    say(f'Preview: {address}   (its self-check: {address}check.html)')
    say('Close this window, or press Ctrl+C, to stop the preview.')
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ----- all of it


def build(check: bool = True) -> str:
    """Builds the page into web/dist/bach and web/dist/bach.zip; returns the page's folder."""
    site = read_site()
    target = os.path.join(DIST, FOLDER_NAME)
    staging = os.path.join(BUILD, 'assets')                # the versioned folder, before it gets its name
    for folder in (staging, target):
        shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(staging)
    os.makedirs(os.path.join(target, 'v'))

    say('1. Checking the trained models and writing them for the page')
    catalog, checks = stage_models(staging)
    if not catalog:
        raise BuildError('There is no trained model to put on the page.')

    say('2. Writing the kernel, the music symbols and the fonts')
    from kernel import module
    with open(os.path.join(staging, 'kernel.wasm'), 'wb') as file:
        file.write(module())
    shutil.copytree(os.path.join(SOURCE, 'js'), os.path.join(staging, 'js'))
    shutil.copyfile(os.path.join(SOURCE, 'style.css'), os.path.join(staging, 'style.css'))
    shutil.copytree(os.path.join(SOURCE, 'media'), os.path.join(staging, 'media'))      # pictures the page shows
    outlines = glyph_outlines()
    write_glyphs(os.path.join(staging, 'js', 'glyphs.js'), outlines)
    write_fonts(os.path.join(staging, 'fonts'))
    with open(os.path.join(staging, 'check.json'), 'wt', encoding='utf-8') as file:
        json.dump({'models': checks}, file, separators=(',', ':'))

    say('3. Drawing the icons and the picture for social networks')
    draw_pictures(target, outlines)

    say('4. Writing the page')
    assets_name = fingerprint(staging)
    assets = os.path.join(target, 'v', assets_name)
    shutil.move(staging, assets)
    write_page(target, assets_name, site, catalog)

    if check:
        say('5. The page checks itself')
        if not node_check(assets):
            say('    Node.js is not installed, so the page\'s own code was not run here. Open check.html in the')
            say('    preview ("step 6 - build_web.bat" --serve) or after uploading to check it in a browser.')

    say('6. Packing web/dist/bach.zip for uploading')
    write_zip(target, os.path.join(DIST, f'{FOLDER_NAME}.zip'))

    say()
    say(f'Done: {target}')
    say(f'      {folder_size(target) / 1e6:.1f} MB, {len(catalog)} model{"" if len(catalog) == 1 else "s"}, for {site["url"]}')
    say(f'      Upload the folder "{FOLDER_NAME}" (or {FOLDER_NAME}.zip, unpacked) into the folder of your website,')
    say('      next to WordPress\'s files (see web/README.md).')
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description='Builds the bach21 web page into web/dist/bach.')
    parser.add_argument('--serve', action='store_true', help='afterwards, show the page in the browser from this computer')
    parser.add_argument('--serve-only', action='store_true', help='only show the last build, without building again')
    parser.add_argument('--no-check', action='store_true', help='skip the page\'s self-check under Node.js')
    parser.add_argument('--no-browser', action='store_true', help='with --serve: do not open the browser')
    arguments = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):              # folder names may hold letters a console cannot show
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')
    try:
        if not arguments.serve_only:
            build(check=not arguments.no_check)
        if arguments.serve or arguments.serve_only:
            if not os.path.isfile(os.path.join(DIST, FOLDER_NAME, 'index.html')):
                raise BuildError('There is no built page to show yet. Build it first.')
            serve(open_browser=not arguments.no_browser)
    except BuildError as error:
        say()
        say(f'The build stopped: {error}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
