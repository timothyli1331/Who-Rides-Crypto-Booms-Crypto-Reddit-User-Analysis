"""Who drives bubbles: newcomers, returners and stayers month by month (Part IV, Eric).

Start with ``from crypto424.bubbles import saved``: ``saved.load()`` reads the packaged result tables
and ``saved.validate()`` checks them. ``analysis.run()`` recomputes every table from the group's
Drive inputs (``authors/``, ``seen.pkl``, the Step 5 files, ``community_clusters.parquet`` and the
social-dimensions scores). ``scan`` holds the optional Reddit-wide scan and its analyses.
Nothing downloads, fits or reads Drive on import.
"""
