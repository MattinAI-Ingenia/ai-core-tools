import { screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { FormSelect } from '../../src/components/ui/FormField';
import { renderWithProviders, tr } from './testUtils';

const SERVICES = [
  { service_id: 1, name: 'ok' },
  { service_id: 2, name: 'broken', last_error: 'quota exhausted' },
];
const OPTIONS = SERVICES.map((s) => ({ value: s.service_id, label: s.name }));

function renderSelect(value: number) {
  return renderWithProviders(
    <FormSelect label="Embedding" id="emb" value={value} onChange={() => {}} options={OPTIONS} serviceOptions={SERVICES} />,
    { path: '/' },
  );
}

describe('FormSelect serviceOptions', () => {
  it('outlines the select and says why when the selected service is failing', () => {
    renderSelect(2);
    expect(screen.getByLabelText('Embedding')).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByText(tr('serviceFailure.avoidUsing', { message: 'quota exhausted' }))).toBeInTheDocument();
  });

  it('stays quiet for a healthy selection', () => {
    renderSelect(1);
    expect(screen.getByLabelText('Embedding')).toHaveAttribute('aria-invalid', 'false');
    expect(screen.queryByText(/quota exhausted/)).not.toBeInTheDocument();
  });
});
