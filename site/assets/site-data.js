export async function fetchSiteData(path, errorMessage) {
  const response = await fetch(`./${path}`);
  if (!response.ok) throw new Error(errorMessage);
  if (!path.endsWith(".gz")) return response.json();
  return new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).json();
}
