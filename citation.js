// The displayed reference and clipboard text always come from the same format.
export default function ({ parentElement, data }) {
  const reference = parentElement.querySelector('.citation-box');
  const button = parentElement.querySelector('.citation-copy');
  const status = parentElement.querySelector('[role=status]');
  reference.textContent = data.text;
  reference.classList.toggle('bibtex', data.format === 'BibTeX');
  status.textContent = '';
  let timer, disposed = false;
  button.onclick = async () => {
    clearTimeout(timer);
    status.textContent = '';
    try {
      await navigator.clipboard.writeText(data.text);
      if (disposed) return;
      status.textContent = '已复制';
      timer = setTimeout(() => { status.textContent = ''; }, 2300);
    } catch {
      if (disposed) return;
      // If clipboard permission is denied, keep the citation selectable.
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(reference);
      selection?.removeAllRanges();
      selection?.addRange(range);
      status.textContent = '浏览器未允许自动复制，请手动复制上方引文。';
    }
  };
  return () => {
    disposed = true;
    clearTimeout(timer);
    button.onclick = null;
  };
}
