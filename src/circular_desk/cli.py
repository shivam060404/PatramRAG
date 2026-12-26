import json
from pathlib import Path
from typing import Literal

import typer

from . import evaluation, service, store
from .doctor import inspect_host

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


@app.command()
def doctor(profile: Literal["cpu", "gpu"] = typer.Option("cpu")):
    report = inspect_host(profile)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise typer.Exit(1)


@app.callback()
def main():
    pass


@app.command()
def ingest(
    collection: str = typer.Option(...),
    input: Path = typer.Option(...),
    dpi: int = 180,
    page_cap: int = 500,
    pixel_cap: int = 16000000,
):
    store.ingest(collection, store.ROOT / input, dpi, page_cap, pixel_cap)


@app.command()
def read(
    collection: str = typer.Option(...),
    reader: str = typer.Option(...),
    resume: bool = False,
):
    store.read(collection, reader, resume)


@app.command()
def index(collection: str = typer.Option(...), variant: str = typer.Option(...)):
    for v in variant.split(","):
        service.index(collection, v)


@app.command()
def ask(
    collection: str = typer.Option(...),
    variant: str = typer.Option(...),
    question: str = typer.Option(...),
    visual: Literal["off", "selective", "always"] = "off",
    fresh: bool = False,
):
    print(
        json.dumps(
            service.ask(collection, variant, question, visual, not fresh), indent=2
        )
    )


@app.command()
def prepare(
    dataset: Literal["vidore-energy"] = typer.Option(...),
    config: Path = typer.Option(...),
):
    from .benchmark import prepare as build

    build(store.get(store.ROOT / config))


@app.command()
def predict(
    collection: str = typer.Option(...),
    variant: str = typer.Option(...),
    run: str = typer.Option(...),
):
    evaluation.predict(collection, variant, run)


@app.command()
def score(run: str = typer.Option(...)):
    evaluation.score(run)


@app.command()
def report(run: str = typer.Option(...)):
    evaluation.report(run)


if __name__ == "__main__":
    app()
