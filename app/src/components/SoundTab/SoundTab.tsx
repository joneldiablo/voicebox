import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Download, Loader2, Music, RefreshCw, Sparkles, Trash2, X } from 'lucide-react';
import { apiClient } from '@/lib/api/client';
import type {
  SoundEngineId,
  SoundEngineListResponse,
  SoundGenerationResponse,
  SoundKind,
  SoundReferenceMode,
} from '@/lib/api/types';

const ENGINE_KIND: Record<SoundEngineId, SoundKind> = {
  musicgen: 'music',
  musicgen_melody: 'music',
  stable_audio_sfx: 'sfx',
};

const DEFAULT_ENGINE: Record<SoundKind, SoundEngineId> = {
  music: 'musicgen',
  sfx: 'stable_audio_sfx',
};

function readFileBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result ?? '');
      resolve(result.includes(',') ? result.slice(result.indexOf(',') + 1) : result);
    };
    reader.onerror = () => reject(reader.error ?? new Error('Failed to read file'));
    reader.readAsDataURL(file);
  });
}

function isActive(status: SoundGenerationResponse['status']): boolean {
  return status === 'queued' || status === 'loading_model' || status === 'generating';
}

export function SoundTab() {
  const { t } = useTranslation();
  const [engines, setEngines] = useState<SoundEngineListResponse['engines']>([]);
  const [generations, setGenerations] = useState<SoundGenerationResponse[]>([]);
  const [kind, setKind] = useState<SoundKind>('music');
  const [engine, setEngine] = useState<SoundEngineId>('musicgen');
  const [prompt, setPrompt] = useState('');
  const [duration, setDuration] = useState(8);
  const [seed, setSeed] = useState('');
  const [referenceFile, setReferenceFile] = useState<File | null>(null);
  const [referenceMode, setReferenceMode] = useState<SoundReferenceMode>('melody');
  const [submitting, setSubmitting] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const maxDuration = kind === 'sfx' ? 120 : 30;
  const availableEngines = useMemo(
    () => engines.filter((e) => ENGINE_KIND[e.engine] === kind),
    [engines, kind],
  );
  const currentEngine = availableEngines.find((e) => e.engine === engine) ?? availableEngines[0];
  const activeCount = generations.filter((g) => isActive(g.status)).length;

  const load = useCallback(async () => {
    try {
      const [engineList, list] = await Promise.all([
        apiClient.getSoundEngines(),
        apiClient.listSoundGenerations(),
      ]);
      setEngines(engineList.engines);
      setGenerations(list.generations);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (activeCount === 0) return;
    const timer = window.setInterval(() => {
      void apiClient
        .listSoundGenerations()
        .then((res) => setGenerations(res.generations))
        .catch(() => {});
    }, 2000);
    return () => window.clearInterval(timer);
  }, [activeCount]);

  const handleKind = (next: SoundKind) => {
    setKind(next);
    setEngine(DEFAULT_ENGINE[next]);
    setReferenceMode(next === 'sfx' ? 'style' : 'melody');
    setDuration((d) => Math.min(d, next === 'sfx' ? 120 : 30));
  };

  const handleSubmit = async () => {
    const trimmed = prompt.trim();
    if (!trimmed) {
      setError(t('sound.errors.emptyPrompt'));
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const reference_audio_base64 = referenceFile
        ? await readFileBase64(referenceFile)
        : undefined;
      const created = await apiClient.generateSound({
        prompt: trimmed,
        kind,
        engine: currentEngine?.engine ?? engine,
        duration: Math.min(Math.max(duration, 1), maxDuration),
        seed: seed.trim() === '' ? null : Number(seed),
        reference_audio_base64,
        reference_mode: referenceMode,
      });
      setGenerations((prev) => [created, ...prev.filter((g) => g.id !== created.id)]);
      setPrompt('');
      setReferenceFile(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (id: string) => {
    try {
      const updated = await apiClient.cancelSoundGeneration(id);
      setGenerations((prev) => prev.map((g) => (g.id === id ? updated : g)));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await apiClient.deleteSoundGeneration(id);
      setGenerations((prev) => prev.filter((g) => g.id !== id));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    await load();
    setRefreshing(false);
  };

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-5 p-6" data-page="sound">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-semibold">
            <Music className="h-6 w-6" />
            {t('sound.title')}
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">{t('sound.subtitle')}</p>
        </div>
        <button
          type="button"
          onClick={() => void handleRefresh()}
          className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted"
        >
          <RefreshCw className={refreshing ? 'h-4 w-4 animate-spin' : 'h-4 w-4'} />
          {t('sound.refresh')}
        </button>
      </header>

      {error && (
        <div className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {error}
        </div>
      )}

      <section className="rounded-xl border border-border bg-card p-4">
        <div className="mb-3 inline-flex rounded-lg border border-border p-1">
          {(['music', 'sfx'] as SoundKind[]).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => handleKind(k)}
              className={`rounded-md px-3 py-1.5 text-sm ${
                kind === k ? 'bg-primary text-primary-foreground' : 'hover:bg-muted'
              }`}
            >
              {k === 'music' ? t('sound.kind.music') : t('sound.kind.sfx')}
            </button>
          ))}
        </div>

        <label className="mb-1 block text-sm font-medium" htmlFor="sound-prompt">
          {t('sound.prompt')}
        </label>
        <textarea
          id="sound-prompt"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={3}
          placeholder={
            kind === 'music'
              ? t('sound.placeholder.music')
              : t('sound.placeholder.sfx')
          }
          className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-ring"
        />

        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          <div>
            <label className="mb-1 block text-sm font-medium" htmlFor="sound-engine">
              {t('sound.engine')}
            </label>
            <select
              id="sound-engine"
              value={currentEngine?.engine ?? engine}
              onChange={(e) => setEngine(e.target.value as SoundEngineId)}
              className="w-full rounded-md border border-border bg-background px-2.5 py-2 text-sm"
            >
              {availableEngines.map((item) => (
                <option key={item.engine} value={item.engine}>
                  {item.display_name}
                  {item.models[0] && !item.models[0].downloaded ? ' — not downloaded' : ''}
                </option>
              ))}
            </select>
            {currentEngine?.models[0]?.licence && (
              <p className="mt-1 text-xs text-muted-foreground">
                {currentEngine.models[0].licence}
                {currentEngine.models[0].commercial_use === false ? ' · non-commercial' : ''}
              </p>
            )}
          </div>

          <div>
            <label className="mb-1 block text-sm font-medium" htmlFor="sound-duration">
              {t('sound.duration')} ({duration}s)
            </label>
            <input
              id="sound-duration"
              type="range"
              min={1}
              max={maxDuration}
              value={Math.min(duration, maxDuration)}
              onChange={(e) => setDuration(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <label className="mb-1 block text-sm font-medium" htmlFor="sound-seed">
              {t('sound.seed')}
            </label>
            <input
              id="sound-seed"
              type="number"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
              placeholder={t('sound.seedPlaceholder')}
              className="w-full rounded-md border border-border bg-background px-2.5 py-2 text-sm"
            />
          </div>
        </div>

        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-sm font-medium" htmlFor="sound-reference">
              {t('sound.reference')}
            </label>
            <input
              id="sound-reference"
              type="file"
              accept="audio/*"
              onChange={(e) => setReferenceFile(e.target.files?.[0] ?? null)}
              className="block w-full text-sm text-muted-foreground file:mr-3 file:rounded-md file:border file:border-border file:bg-background file:px-2.5 file:py-1.5 file:text-sm"
            />
          </div>
          <div>
            <label className="mb-1 block text-sm font-medium" htmlFor="sound-refmode">
              {t('sound.referenceMode')}
            </label>
            <select
              id="sound-refmode"
              value={referenceMode}
              onChange={(e) => setReferenceMode(e.target.value as SoundReferenceMode)}
              className="w-full rounded-md border border-border bg-background px-2.5 py-2 text-sm"
            >
              {kind === 'music' ? (
                <>
                  <option value="melody">{t('sound.mode.melody')}</option>
                  <option value="continuation">{t('sound.mode.continuation')}</option>
                </>
              ) : (
                <>
                  <option value="style">{t('sound.mode.style')}</option>
                  <option value="continuation">{t('sound.mode.continuation')}</option>
                </>
              )}
            </select>
          </div>
        </div>

        <div className="mt-4 flex items-center justify-end">
          <button
            type="button"
            disabled={submitting}
            onClick={() => void handleSubmit()}
            className="inline-flex items-center gap-2 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
          >
            {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
            {t('sound.generate')}
          </button>
        </div>
      </section>

      <section>
        <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-muted-foreground">
          {t('sound.recent')}
        </h2>
        {generations.length === 0 ? (
          <p className="rounded-xl border border-dashed border-border p-6 text-center text-sm text-muted-foreground">
            {t('sound.empty')}
          </p>
        ) : (
          <ul className="flex flex-col gap-3">
            {generations.map((gen) => (
              <li key={gen.id} className="rounded-xl border border-border bg-card p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      <span className="rounded bg-muted px-1.5 py-0.5 uppercase">{gen.kind}</span>
                      <span>{gen.engine}</span>
                      <span>{gen.status}</span>
                      {isActive(gen.status) && gen.queue_position != null && (
                        <span>· queue #{gen.queue_position + 1}</span>
                      )}
                      {gen.duration ? <span>· {gen.duration.toFixed(1)}s</span> : null}
                    </div>
                    <p className="mt-1 break-words text-sm">{gen.prompt}</p>
                    {gen.error && gen.status === 'failed' && (
                      <p className="mt-1 break-words text-xs text-destructive">{gen.error}</p>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    {isActive(gen.status) && (
                      <button
                        type="button"
                        onClick={() => void handleCancel(gen.id)}
                        className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted"
                      >
                        <X className="h-3.5 w-3.5" />
                        {t('sound.cancel')}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => void handleDelete(gen.id)}
                      className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted"
                      aria-label={t('sound.delete')}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
                {gen.status === 'completed' && (
                  <div className="mt-3 flex flex-col gap-2">
                    <audio controls preload="none" className="w-full" src={apiClient.soundAudioUrl(gen.id)} />
                    <div className="flex items-center gap-2 text-xs">
                      <a
                        href={apiClient.soundExportUrl(gen.id, 'wav')}
                        className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 hover:bg-muted"
                      >
                        <Download className="h-3.5 w-3.5" /> WAV
                      </a>
                      <a
                        href={apiClient.soundExportUrl(gen.id, 'mp3')}
                        className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 hover:bg-muted"
                      >
                        <Download className="h-3.5 w-3.5" /> MP3
                      </a>
                    </div>
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
