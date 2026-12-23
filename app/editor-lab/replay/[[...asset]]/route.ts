import path from "node:path";
import { replayResponse } from "@/lib/server/rally-replay.mjs";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function GET(request: Request, { params }: { params: Promise<{ asset?: string[] }> }) {
  const { asset = [] } = await params;
  return replayResponse(request, asset.join("/"), path.join(process.cwd(), "analysis/contact_viewer"));
}

export const HEAD = GET;
