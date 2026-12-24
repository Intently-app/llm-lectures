/** Loads a file written by the export scripts in tools/. */
export async function loadData<T>(name: string): Promise<T> {
  const r = await fetch(`${import.meta.env.BASE_URL}data/${name}.json`);
  if (!r.ok) throw new Error(`Missing data file ${name}.json (${r.status})`);
  return r.json();
}

export async function loadBytes(file: string): Promise<ArrayBuffer> {
  const r = await fetch(`${import.meta.env.BASE_URL}data/${file}`);
  if (!r.ok) throw new Error(`Missing data file ${file} (${r.status})`);
  return r.arrayBuffer();
}
