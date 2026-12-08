"""Graphical TUI command."""

from pathlib import Path

import click

from .app import main


@main.command("ui")
@click.argument("path", required=False, type=click.Path(path_type=Path))
@click.option("--tab", type=click.Choice(["local", "youtube", "spotify"]), default="local", show_default=True)
@click.option("--gfx", "protocol", type=click.Choice(["sixel", "kitty", "iterm"]), help="Force an image protocol")
@click.option("--cell", help="Terminal cell size in pixels, e.g. 10x20 (fixes image/text overlap)")
@click.option("--colors", type=click.IntRange(8, 255), default=64, show_default=True, help="Sixel palette size")
@click.option("--snapshot", type=click.Path(path_type=Path), help="Render one demo frame to a PNG and exit")
def ui_cmd(path, tab, protocol, cell, colors, snapshot):
    """Graphical player in the terminal: spinning vinyl, synced lyrics, YouTube Music & Spotify.

    \b
    PATH  audio file or folder to open in the Local tab (default ~/Music)
    Needs an image-capable terminal (Windows Terminal 1.22+, WezTerm, Kitty, iTerm2, foot).
    Install extras:  pip install "music-cli[tui]"
    """
    try:
        from ..tui.app import App
    except ImportError as e:  # pragma: no cover
        raise click.ClickException(f'Missing dependency ({e.name}). Run: pip install "music-cli[tui]"') from e

    if snapshot:
        from ..tui.demo import render_demo

        render_demo(snapshot)
        click.echo(f"Wrote {snapshot}")
        return
    size = None
    if cell:
        try:
            cw, ch = cell.lower().split("x")
            size = (int(cw), int(ch))
        except ValueError as e:
            raise click.BadParameter("use WxH, e.g. 10x20", param_hint="--cell") from e
    App(path=path, tab=tab, protocol=protocol, cell=size, colors=colors).run()
