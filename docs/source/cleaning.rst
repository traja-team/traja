Gaps, Jumps and Stops
=====================

Tracking errors can be removed and filled before analysis:

.. code-block:: python

    df = traja.remove_jumps(df, max_speed=100)
    df = traja.fill_gaps(df, max_gap=10)

For several animals, clean each trajectory separately.

.. autofunction:: traja.cleaning.remove_jumps

.. autofunction:: traja.cleaning.fill_gaps

Stops
-----

.. autofunction:: traja.cleaning.find_stops
