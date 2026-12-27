import AuthForm from "../auth-ui";
export const metadata = { title: "Sign in to TaskMint" };
export default function Login() {
  return <AuthForm mode="login" />;
}
