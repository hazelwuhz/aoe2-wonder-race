# Native viewer: eight seats and Gaia (issue #187)

These images come from `aoe2view` with no display and no sprite package, using
the headless image mode added for #187. Every object falls back to a plain shape
in its owner's colour.

- `eight_seats_observer_4min.png`: the open map (acclivity#1) at 4:00 with eight
  boom players and no fog. Each seat has its own colour in the legend, on the
  buildings, on the ring under each unit and on the minimap.
- `eight_seats_seat1_view_10min.png`: the walled map (fortress#0) at 10:00 seen by
  seat 1 with fog on. Seat 8's walls and one of its buildings show where seat 1
  has explored. The legend shows only seat 1, because a seat view hides the
  other seats' numbers.
- `two_seats_main_5min.png`: a generated two-seat map at 5:00 on main.

The eight-seat images need the 8-seat editor maps, which load once #194 is
merged; they were made on a local build of main with #194 merged in.

## Commands

```sh
cmake --build build --target aoe2view
# One frame as a PNG, without a window:
AOE2VIEW_SHOT=out.png AOE2VIEW_AT=240 AOE2VIEW_ZOOM=0.5 \
  ./build/aoe2view --players 8 --map acclivity#1 --policy boom --no-fog
```

Optional settings: `AOE2VIEW_SIZE=1600x900`, `AOE2VIEW_CENTER=60,60` (tiles;
the default is seat 1's Town Center). Without `AOE2VIEW_SHOT` the viewer opens
its window as before.
