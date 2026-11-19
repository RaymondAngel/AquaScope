const picker = document.querySelector('#molecule');
function updateExample() {
  const example = window.AQUASCOPE_EXAMPLES[picker.value];
  document.querySelector('#structure').src = `assets/${picker.value}.svg`;
  document.querySelector('#structure').alt = `${example.name} chemical structure rendered by RDKit`;
  document.querySelector('#molecule-name').textContent = example.name;
  document.querySelector('#smiles').textContent = example.smiles;
  document.querySelector('#logs').textContent = example.logS.toFixed(2);
  document.querySelector('#conversion').textContent = `≈ ${(10 ** example.logS).toPrecision(3)} mol/L · ${(10 ** example.logS * example.weight).toPrecision(3)} g/L`;
  document.querySelector('#weight').textContent = `${example.weight.toFixed(2)} g/mol`;
  document.querySelector('#logp').textContent = example.logP.toFixed(2);
  document.querySelector('#partition').textContent = example.partition;
}
picker.addEventListener('change', updateExample);
updateExample();
if (window.AQUASCOPE_DEMO_URL) {
  try {
    const url = new URL(window.AQUASCOPE_DEMO_URL);
    if (url.protocol === 'https:') {
      const link = document.querySelector('#live-demo');
      link.href = url.href; link.hidden = false;
      document.querySelector('#demo-status').hidden = true;
    }
  } catch { /* Keep the honest deployment status until a valid HTTPS URL is supplied. */ }
}
