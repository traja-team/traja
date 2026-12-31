Zones
=====

Time in zones of an arena, such as the center of an open field, is calculated with
:func:`~traja.zones.zone_metrics`. A zone is a list of corners, or a shapely polygon:

.. code-block:: python

    zones = {
        "center": traja.rectangle(-20, -20, 20, 20),
        "nest": traja.circle(60, 60, 10),
        "corner": [(-80, -80), (-60, -80), (-80, -60)],
    }
    traja.zone_metrics(df, zones)
    traja.zone_metrics(df, zones, id_col="animal")

    df.traja.plot()
    traja.plot_zones(zones)

.. autofunction:: traja.zones.zone_metrics

.. autofunction:: traja.zones.in_zone

.. autofunction:: traja.zones.plot_zones

.. autofunction:: traja.zones.rectangle

.. autofunction:: traja.zones.circle
