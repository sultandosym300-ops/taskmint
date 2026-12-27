import AuthForm from "../auth-ui";
export const metadata = { title: "Create your TaskMint account" };
export default function Register() {
  return <AuthForm mode="register" />;
}
