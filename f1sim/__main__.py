"""python -m f1sim [n_sims]: fetch -> model -> Monte Carlo -> site/index.html"""
import sys

from . import build, fetch, model, run, track, weekend

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    fetch.fetch_all(log=lambda *_: None)
    fetch.fetch_practice(log=lambda *_: None)
    track.load()
    model.build()
    run.main(n)
    weekend.build()
    print("wrote", build.build())
