'use strict';

/**
 * ASCII scatter plot of 2D points, with optional mode centres marked
 * as 'O'. Density is shown with a small ramp so clusters are visible
 * in a plain terminal / text file — no plotting dependency needed.
 */
function asciiScatter(points, modes = [], { width = 61, height = 25, range = 3.2 } = {}) {
  const grid = Array.from({ length: height }, () => new Array(width).fill(0));
  const toCell = (x, y) => {
    const col = Math.round(((x + range) / (2 * range)) * (width - 1));
    const row = Math.round(((range - y) / (2 * range)) * (height - 1));
    return [row, col];
  };
  for (const [x, y] of points) {
    const [row, col] = toCell(x, y);
    if (row >= 0 && row < height && col >= 0 && col < width) grid[row][col]++;
  }
  const ramp = ' .:*#@';
  const lines = grid.map((row) =>
    row.map((c) => ramp[Math.min(c, ramp.length - 1)]).join('')
  );
  // Overlay mode centres last so they stay visible inside clusters.
  for (const [x, y] of modes) {
    const [row, col] = toCell(x, y);
    if (row >= 0 && row < height && col >= 0 && col < width) {
      lines[row] = lines[row].slice(0, col) + 'O' + lines[row].slice(col + 1);
    }
  }
  return lines.join('\n');
}

module.exports = { asciiScatter };
