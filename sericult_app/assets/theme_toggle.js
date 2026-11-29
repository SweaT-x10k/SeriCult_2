(() => {
  const root = document.documentElement;
  if (root.hasAttribute('data-sericult-theme')) return;

  const menuSelector = '[data-testid="stMainMenu"]';
  const menuButtonSelector = '[data-testid="stMainMenuButton"]';
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'sericult-theme-toggle';

  function syncTheme() {
    const app = document.querySelector('[data-testid="stApp"]');
    if (!app) return;
    const dark = getComputedStyle(app).colorScheme === 'dark';
    const theme = dark ? 'dark' : 'light';
    if (root.dataset.sericultTheme !== theme) root.dataset.sericultTheme = theme;
    const label = dark ? 'Light mode' : 'Dark mode';
    if (toggle.textContent !== label) toggle.textContent = label;
    const menu = document.querySelector(menuSelector);
    if (menu && toggle.nextElementSibling !== menu) menu.before(toggle);
  }

  toggle.addEventListener('click', () => {
    const opener = document.querySelector(menuButtonSelector);
    if (!opener || toggle.disabled) return;
    const nextTheme = root.dataset.sericultTheme === 'dark' ? 'Light' : 'Dark';
    const alreadyOpen = opener.getAttribute('aria-expanded') === 'true';
    toggle.disabled = true;
    root.dataset.sericultSwitching = '';
    if (!alreadyOpen) opener.click();

    // Delegate to the native menu so widgets, tables and the saved browser
    // preference all switch using Streamlit's own theme provider.
    function selectTheme(attempts) {
      const choice = document.querySelector(`[data-testid="stMainMenuItem-theme-${nextTheme}"]`);
      if (!choice && attempts > 0) {
        setTimeout(() => selectTheme(attempts - 1), 16);
        return;
      }
      choice?.click();
      if (opener.getAttribute('aria-expanded') === 'true') opener.click();
      delete root.dataset.sericultSwitching;
      toggle.disabled = false;
      toggle.focus({preventScroll: true});
      syncTheme();
    }
    selectTheme(12);
  });

  let pending = false;
  const observer = new MutationObserver(() => {
    if (pending) return;
    pending = true;
    setTimeout(() => {
      pending = false;
      syncTheme();
    });
  });
  observer.observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ['class']});
  syncTheme();
})();
