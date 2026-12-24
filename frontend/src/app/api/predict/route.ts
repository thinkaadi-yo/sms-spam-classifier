import { NextResponse } from "next/server";


export async function POST(request: Request) {
  const apiUrl = process.env.API_URL || "http://localhost:8000";

  try {
    const body = await request.json();

    if (
      typeof body.message !== "string" ||
      !body.message.trim()
    ) {
      return NextResponse.json(
        { detail: "Message cannot be empty." },
        { status: 400 }
      );
    }

    const forwardedFor = request.headers.get("x-forwarded-for");

    const clientIp = forwardedFor
      ? forwardedFor.split(",")[0].trim()
      : "unknown";

    const response = await fetch(`${apiUrl}/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Client-IP": clientIp,
      },
      body: JSON.stringify(body),
      cache: "no-store",
    });

    const data = await response.json();

    return NextResponse.json(data, {
      status: response.status,
    });
  } catch {
    return NextResponse.json(
      {
        detail:
          "Unable to connect to the prediction service. Please check whether the API is running.",
      },
      { status: 502 }
    );
  }
}
