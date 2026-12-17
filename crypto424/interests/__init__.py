"""Interest segments: who joins crypto subreddits and who stays (Part III, Heidi Hu).

Start with ``from crypto424.interests import saved``: ``saved.load()`` reads the packaged result
tables and ``saved.validate()`` checks them. Recomputing needs the group's Drive inputs:
``segments.run()`` (who stays) and ``joining.run()`` (who joins). ``panel.scan()`` downloads the
random panel of all commenters. Nothing downloads, fits or reads Drive on import.
"""
