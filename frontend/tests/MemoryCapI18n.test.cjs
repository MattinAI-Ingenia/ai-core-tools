const test = require('node:test');
const assert = require('node:assert/strict');

const STRATEGIES = ['oldest', 'least_useful', 'least_recalled'];

for (const language of ['en', 'es']) {
  test(`${language}: cap strategies and their help are exactly the supported ones`, () => {
    const { memoryForm, memoryFacts } = require(`../src/i18n/locales/${language}/common.json`);
    assert.deepEqual(Object.keys(memoryForm.capStrategies), STRATEGIES);
    assert.deepEqual(Object.keys(memoryForm.capStrategyHelp), STRATEGIES);
    assert.ok(memoryForm.capAdminOnly);
    assert.match(memoryForm.validation.maxFactsBelowSaved, /\{\{min\}\}/);
    assert.ok(memoryFacts.columns.score);
    assert.ok(memoryFacts.columns.recallCount);
  });
}
