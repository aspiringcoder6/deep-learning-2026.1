// Preserve whitespace so the marked drafts can also be read and copied in full.
export function compareText(before, after) {
  const previous = before.match(/\S+\s*|\s+/gu) || [];
  const current = after.match(/\S+\s*|\s+/gu) || [];
  let start = 0;
  while (start < Math.min(previous.length, current.length) && previous[start] === current[start]) start++;
  let endBefore = previous.length;
  let endAfter = current.length;
  while (endBefore > start && endAfter > start && previous[endBefore - 1] === current[endAfter - 1]) {
    endBefore--;
    endAfter--;
  }
  const width = endAfter - start + 1;
  const cells = (endBefore - start + 1) * width;
  if (cells > 800_000) return null;

  const lengths = new Uint32Array(cells);
  for (let i = endBefore - 1; i >= start; i--) {
    for (let j = endAfter - 1; j >= start; j--) {
      const k = (i - start) * width + j - start;
      lengths[k] = previous[i] === current[j] ? lengths[k + width + 1] + 1 :
        Math.max(lengths[k + width], lengths[k + 1]);
    }
  }

  const head = previous.slice(0, start).join("");
  const left = [{ text: head, changed: false }];
  const right = [{ text: head, changed: false }];
  const push = (list, text, changed) => {
    const last = list.at(-1);
    if (last.changed === changed) last.text += text;
    else list.push({ text, changed });
  };
  let i = start;
  let j = start;
  while (i < endBefore || j < endAfter) {
    const k = (i - start) * width + j - start;
    if (i < endBefore && j < endAfter && previous[i] === current[j]) {
      push(left, previous[i++], false);
      push(right, current[j++], false);
    } else if (i < endBefore && (j === endAfter || lengths[k + width] >= lengths[k + 1])) {
      push(left, previous[i++], true);
    } else {
      push(right, current[j++], true);
    }
  }

  const tail = previous.slice(endBefore).join("");
  push(left, tail, false);
  push(right, tail, false);
  return { left, right };
}
