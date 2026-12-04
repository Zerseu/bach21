"""The splash screen shown while the GUI starts: a title page that signs itself B-A-C-H.

Starting takes a few seconds, nearly all of it spent loading PyTorch and music21. The splash appears
as soon as Qt is running, and shows how far the start has come in notes instead of a progress bar:
the four notes B flat, A, C and B natural. In German they are called B, A, C and H, and Bach wrote
his name into his music with them (most famously in the last, unfinished fugue of The Art of Fugue).
They stand on the staff in pencil from the beginning; every step of the start that finishes writes
one more of them in ink (see app.main for the steps).

Nothing here imports PyTorch or music21, which is why the splash is up almost at once.
"""
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

from gui import theme
from gui.engraving import TREBLE, layout
from gui.render import MusicFont, paint_system
from gui.vocab import decode

MOTIF = ('B-4_1', 'A4_1', 'C5_1', 'B4_1')   # quarter notes B flat, A, C, B natural: one bar of 4/4
LETTERS = 'BACH'                            # their German names, written under the notes
WIDTH, HEIGHT = 580, 400                    # size of the splash, in pixels
STAFF_SPACE = 11.0                          # pixels per staff space
STAFF_TOP = 206                             # y of the top staff line
PENCIL = 44                                 # opacity (0 to 255) of the notes not yet inked


class Splash(QSplashScreen):
    """The title page. advance() inks the next note of the motif and says what is being loaded."""

    def __init__(self, font: MusicFont):
        screen = QGuiApplication.primaryScreen()
        ratio = screen.devicePixelRatio() if screen else 1.0
        # QSplashScreen takes its size from a pixmap. This one is only the paper colour; everything
        # else is drawn as vectors in drawContents, so it is sharp on any screen.
        page = QPixmap(round(WIDTH * ratio), round(HEIGHT * ratio))
        page.setDevicePixelRatio(ratio)
        page.fill(QColor(theme.PAPER))
        super().__init__(page)
        self.font_ = font
        self.inked = 0            # how many notes of the motif are written in ink
        self.status = ''          # what is being loaded, shown at the foot of the page
        self._system = layout([decode(token) for token in MOTIF], clef=TREBLE).systems[0]

    def advance(self, status: str):
        """A step of the start is done: inks the next note and shows what is being loaded next."""
        self.inked = min(self.inked + 1, len(MOTIF))
        self.status = status
        self.repaint()
        QApplication.processEvents()   # the start blocks the event loop; this lets the page be drawn

    def mousePressEvent(self, event):
        """A click does not hide the splash (QSplashScreen's default): it goes when the window is up."""
        event.ignore()

    def drawContents(self, painter: QPainter):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        page = QRectF(0, 0, WIDTH, HEIGHT)
        centred = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
        ink = QColor(theme.INK)
        pencil = theme.color(theme.INK, PENCIL)
        theme.paint_paper(painter, page, shadow=False)

        # A double rule round the page, as on an engraved title page.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for inset, width, alpha in ((9.5, 1.7, 175), (14.5, 0.7, 150)):
            painter.setPen(QPen(theme.color(theme.INK, alpha), width))
            painter.drawRect(page.adjusted(inset, inset, -inset, -inset))

        # The title block: wordmark, engraved rule, what the program does.
        painter.setPen(ink)
        painter.setFont(theme.title_font(68))
        painter.drawText(QRectF(0, 34, WIDTH, 84), centred, 'bach21')
        theme.paint_ornament(painter, QPointF(WIDTH / 2, 128), 88, theme.color(theme.INK, 170))
        painter.setFont(theme.heading_font(19, italic=True, weight=QFont.Weight.Normal))
        painter.drawText(QRectF(0, 138, WIDTH, 28), centred, 'new music in the manner of Johann Sebastian Bach')

        # The motif: inked notes in the colour of the model's notes, the rest in pencil.
        system, inked = self._system, self.inked
        left = (WIDTH - system.width * STAFF_SPACE) / 2
        staff = QColor(theme.STAFF)

        def color_of(token: Optional[int]) -> QColor:
            if token is None:
                return staff
            return ink if token < inked else pencil

        painter.save()
        painter.translate(left, STAFF_TOP)
        painter.scale(STAFF_SPACE, STAFF_SPACE)
        paint_system(painter, system, self.font_, color_of)
        painter.restore()
        painter.setFont(theme.heading_font(18, italic=True, weight=QFont.Weight.Normal))
        for token, letter in enumerate(LETTERS):
            head = left + (system.boxes[token].head_x + 0.59) * STAFF_SPACE    # 0.59: half a notehead
            painter.setPen(ink if token < inked else pencil)
            painter.drawText(QRectF(head - 20, STAFF_TOP + 6.5 * STAFF_SPACE, 40, 26), centred, letter)

        painter.setPen(QColor(theme.PAPER_MUTED))
        painter.setFont(theme.ui_font(15, italic=True))
        painter.drawText(QRectF(0, HEIGHT - 54, WIDTH, 24), centred, self.status)


def still(font: MusicFont, status: str) -> QImage:
    """The page before any note is inked, as a picture of WIDTH x HEIGHT pixels with `status` at its foot.

    The single-file program shows it while it unpacks itself, before any of this code can run (see
    program.py). It is drawn at one pixel per unit whatever the screen: the program's bootloader knows
    nothing of scaled screens, so Windows enlarges its picture itself, to just the size at which the
    real splash screen then appears.
    """
    splash = Splash(font)
    splash.status = status
    picture = QImage(WIDTH, HEIGHT, QImage.Format.Format_RGB32)
    picture.fill(QColor(theme.PAPER))
    painter = QPainter(picture)
    splash.drawContents(painter)
    painter.end()
    return picture
