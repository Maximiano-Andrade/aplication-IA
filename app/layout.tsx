import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Assistente IA local",
  description: "Converse com modelos de IA executados localmente.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="pt-BR">
      <body>{children}</body>
    </html>
  );
}
