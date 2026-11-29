(() => {
  // Embedded views follow the app, including when Streamlit changes its theme
  // without a Python rerun. Standalone views keep their light defaults.
  if (!window.frameElement) return;
  const parent = window.frameElement.ownerDocument.documentElement;
  const update = () => {
    document.documentElement.dataset.sericultTheme = parent.dataset.sericultTheme || 'light';
  };
  new MutationObserver(update).observe(parent, {
    attributes: true,
    attributeFilter: ['data-sericult-theme'],
  });
  update();
})();
