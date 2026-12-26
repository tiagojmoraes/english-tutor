import { useEffect } from 'react';
import { Stack } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import * as Updates from 'expo-updates';

export default function Layout() {
  // Igual ao MyFinance: abriu, checa update, baixa e recarrega sozinho
  // (a piscadinha). Falha qualquer fica na versão atual, sem incomodar.
  // Só `isEnabled` distingue APK de desenvolvimento — não exigir updateId,
  // porque o APK roda o código embutido e nunca buscaria update.
  useEffect(() => {
    let cancelled = false;
    const applyUpdate = async () => {
      try {
        if (!Updates.isEnabled) return;
        const res = await Updates.checkForUpdateAsync();
        if (cancelled || !res.isAvailable) return;
        await Updates.fetchUpdateAsync();
        if (cancelled) return;
        await Updates.reloadAsync();
      } catch {
        // Fica na versão atual.
      }
    };
    void applyUpdate();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <>
      <StatusBar style="light" />
      <Stack screenOptions={{ headerShown: false }} />
    </>
  );
}
