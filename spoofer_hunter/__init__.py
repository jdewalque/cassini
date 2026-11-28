"""Spoofer hunter: simulation of an autonomous drone that navigates by
matching its camera to a Copernicus map, detects GNSS spoofing and locates
the spoofer.

Package layout (the separation matters, it mirrors the real system):

* ``world``     the fake universe: terrain, true drone physics, camera, the
                spoofer and the radio signals it emits.  Only the simulator
                uses it.
* ``drone``     the onboard software.  It never imports ``world``: it only
                receives sensor packets (``interface.Sensors``) and returns
                commands (``interface.Command``), exactly what it would do on
                a Jetson on a real drone.
* ``sim``       the loop that connects the two and records history.
* ``server``    a small local web server for the live dashboard.
"""
__version__ = "0.1.0"
