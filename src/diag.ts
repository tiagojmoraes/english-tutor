// Diagnostic step markers: each step is written to a small file BEFORE the
// risky native call, so if the app dies natively (white screen), reopening
// shows the last step reached. Cleared on success.
function fs(): any {
  return require('expo-file-system/legacy');
}
function diagPath(): string {
  return `${fs().documentDirectory}diag-step.txt`;
}

export async function markStep(step: string): Promise<void> {
  try {
    await fs().writeAsStringAsync(diagPath(), step);
  } catch {
    // Diagnostics must never break the app.
  }
}

export async function readLastStep(): Promise<string> {
  try {
    const info = await fs().getInfoAsync(diagPath());
    if (!info.exists) return '';
    return (await fs().readAsStringAsync(diagPath())).trim();
  } catch {
    return '';
  }
}

export async function clearStep(): Promise<void> {
  try {
    await fs().deleteAsync(diagPath(), { idempotent: true });
  } catch {
    // ignore
  }
}
