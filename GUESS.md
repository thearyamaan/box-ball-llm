# Guess, written before the test

31 December 2026. The model has not been run on any row yet.

The model walks the carrier along rows of 10, 20, 40 and 80 boxes, with 20%, 50% and 80% balls, 200 rows of each. The question is whether it slips because the row is long or because the carrier is full. Slips are compared at the same box with different loads, and at the same load in different boxes.

## The guess

- What matters more: A long row
- Rows of 10 boxes, 20% balls, fully right: 140 of 200
- Rows of 80 boxes, 20% balls, fully right: 10 of 200
- Rows of 20 boxes, 80% balls, fully right: 85 of 200
- Rows of 80 boxes, 80% balls, fully right: 3 of 200
- Most common slip: Misread the box
- Why: The model writes the carrier count on every line, so it only has to copy it and add or subtract 1. Finding box 57 in a long row is harder. If it looks at the wrong box but numbers its lines correctly, that counts as a misread.
